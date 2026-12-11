"""Evaluate transcript perturbations with frozen M3 pipelines; no fitting."""
from pathlib import Path
import argparse
import hashlib
import json
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
M2 = ROOT.parent / 'preprocessing'
DATA = M2 / 'data/processed'
parser = argparse.ArgumentParser()
parser.add_argument('--context-only', action='store_true',
                    help='Evaluate protected-target-only streams and verify the GloVe negative control.')
args = parser.parse_args()
OUT = ROOT / 'outputs' / ('context_evaluation' if args.context_only else 'formal_evaluation')
OUT.mkdir(parents=True, exist_ok=True)
base = np.column_stack([np.load(DATA / 'acoustic_design.npz')['X'], np.load(DATA / 'lexical_design.npz')['X']])
source_folder = ROOT / 'outputs' / ('context_corruptions' if args.context_only else 'formal_corruptions')
folders = sorted(p.parent for p in source_folder.glob('*/manifest.json'))
expected = {f'{kind}_{rate:02d}pct_seed{seed}' for kind in ('random', 'content') for rate in (5, 15) for seed in range(5)}
assert {p.name for p in folders} == expected
manifests = []
for folder in folders:
    path = folder / 'manifest.json'
    manifest = json.loads(path.read_text())
    metadata = json.loads((folder / 'embedding_metadata.json').read_text())
    assert metadata['manifest_sha256'] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert metadata['no_refitting'] and manifest['full_text_token_audit_passed']
    if args.context_only:
        assert metadata['feature_update_mode'] == 'protected_targets_only'
        assert manifest['target_word_token_audit_passed']
        assert manifest['experiment'] == 'context_only_protected_targets'
        assert not set(manifest['protected_target_indices']).intersection(manifest['changed_indices'])
    manifests.append(manifest)
if args.context_only:
    assert all(m['protected_target_indices'] == manifests[0]['protected_target_indices'] for m in manifests)
    representation_rows = []
    for folder, manifest in zip(folders, manifests):
        with np.load(folder / 'target_representation_changes.npz') as changes:
            assert np.array_equal(changes['target_indices'], manifest['protected_target_indices'])
            assert len(changes['target_indices']) == 300
            assert np.all(changes['glove_l2'] == 0)
            for j, word_index in enumerate(changes['target_indices']):
                representation_rows.append(dict(
                    condition=folder.name, kind=manifest['kind'], rate=manifest['requested_rate'], seed=manifest['seed'],
                    word_index=int(word_index), affected=bool(changes['affected'][j]),
                    gpt2_l2=float(changes['gpt2_l2'][j]),
                    gpt2_relative_l2=float(changes['gpt2_relative_l2'][j]),
                    gpt2_cosine_distance=float(changes['gpt2_cosine_distance'][j]),
                    glove_l2=float(changes['glove_l2'][j])))
    word_changes = pd.DataFrame(representation_rows)
    word_changes.to_csv(OUT / 'target_representation_changes.csv', index=False)
    condition_changes = word_changes.groupby(['condition', 'kind', 'rate', 'seed'], as_index=False).agg(
        n_targets=('word_index', 'size'), affected_fraction=('affected', 'mean'),
        mean_relative_l2=('gpt2_relative_l2', 'mean'), mean_cosine_distance=('gpt2_cosine_distance', 'mean'),
        mean_glove_l2=('glove_l2', 'mean'))
    condition_changes.to_csv(OUT / 'representation_condition_summary.csv', index=False)
reference_scores = pd.read_csv(ROOT / 'outputs/reference/scores.csv').set_index(['model', 'subject', 'roi'])
inputs = sorted(DATA.glob('sub-*_model_inputs.npz'))
assert len(inputs) == 21

def stimulus(E, frozen, test):
    reduced = frozen['pca'].transform(E)
    lagged = np.column_stack([reduced[test - d] for d in frozen['delays']])
    return np.column_stack([base[test], lagged])

def predict(E, C, frozen):
    test = frozen['test_frames']
    X = stimulus(E, frozen, test)
    z = np.column_stack([frozen['confound_scaler'].transform(C[test]), frozen['stimulus_scaler'].transform(X)]) - frozen['zmean']
    beta = np.column_stack([r['beta'] for r in frozen['roi_models']])
    prediction = (z @ beta) * frozen['ysd'] + frozen['ymean']
    assert np.isfinite(prediction).all()
    return prediction

def corr(y, pred):
    return float(np.corrcoef(y, pred)[0, 1]) if np.std(y) > 1e-12 and np.std(pred) > 1e-12 else np.nan

rows, checks = [], []
with threadpool_limits(limits=1):
    for model, embedding in [('G', 'glove'), ('T', 'gpt2')]:
        ref = np.load(DATA / f'{embedding}_reference.npz')
        Eref = ref['tr_vectors']
        conditions = []
        for folder in folders:
            with np.load(folder / f'{embedding}_perturbed.npz') as source:
                assert np.array_equal(source['word_frames'], ref['word_frames'])
                E = source['tr_vectors'].copy()
                assert E.shape == Eref.shape and np.isfinite(E).all()
                if args.context_only:
                    targets = np.asarray(manifests[len(conditions)]['protected_target_indices'], dtype=int)
                    others = np.setdiff1d(np.arange(len(ref['word_frames'])), targets)
                    assert np.array_equal(source['word_vectors'][others], ref['word_vectors'][others])
                    if model == 'G':
                        assert np.array_equal(source['word_vectors'], ref['word_vectors'])
                        assert np.array_equal(E, Eref)
                conditions.append(E)
        for path in inputs:
            subject = path.name.split('_')[0]
            with np.load(path) as source:
                Y, C, rois = source['Y'], source['C'], source['roi_names'].astype(str)
            sse_ref = np.zeros(4)
            sse = np.zeros((20, 4))
            denom = np.zeros(4)
            actual_parts, ref_parts, pred_parts, frame_parts, fold_parts = [], [], [], [], []
            for fold in range(1, 6):
                frozen = joblib.load(ROOT / f'models/reference/{model}/{subject}_fold-{fold}.joblib')
                split = np.load(ROOT / f'splits/{subject}_fold-{fold}.npz')
                train, test = frozen['train_frames'], frozen['test_frames']
                assert np.array_equal(train, split['train']) and np.array_equal(test, split['test'])
                assert np.array_equal(rois, frozen['roi_names'])
                pred_ref = predict(Eref, C, frozen)
                difference = float(np.max(np.abs(pred_ref - frozen['reference_prediction'])))
                assert np.allclose(pred_ref, frozen['reference_prediction'], rtol=1e-7, atol=1e-7)
                checks.append(dict(model=model, subject=subject, fold=fold, max_reference_difference=difference))
                predictions = np.stack([predict(E, C, frozen) for E in conditions])
                if args.context_only and model == 'G':
                    assert np.array_equal(predictions, np.broadcast_to(pred_ref, predictions.shape))
                sse_ref += ((Y[test] - pred_ref) ** 2).sum(axis=0)
                sse += ((Y[test][None] - predictions) ** 2).sum(axis=1)
                denom += ((Y[test] - Y[train].mean(axis=0)) ** 2).sum(axis=0)
                actual_parts.append(Y[test])
                ref_parts.append(pred_ref)
                pred_parts.append(predictions)
                frame_parts.append(test)
                fold_parts.append(np.full(len(test), fold))
            actual, reference = np.concatenate(actual_parts), np.concatenate(ref_parts)
            predictions = np.concatenate(pred_parts, axis=1)
            r2_ref, r2_perturbed = 1 - sse_ref / denom, 1 - sse / denom
            for j, roi in enumerate(rois):
                assert np.isclose(r2_ref[j], reference_scores.loc[(model, subject, roi), 'r2'], rtol=1e-7, atol=1e-7)
                for k, manifest in enumerate(manifests):
                    rows.append(dict(model=model, subject=subject, roi=roi, condition=folders[k].name,
                                     kind=manifest['kind'], rate=manifest['requested_rate'], seed=manifest['seed'],
                                     reference_r2=r2_ref[j], perturbed_r2=r2_perturbed[k, j],
                                     paired_loss=r2_ref[j] - r2_perturbed[k, j],
                                     reference_pearson_r=corr(actual[:, j], reference[:, j]),
                                     perturbed_pearson_r=corr(actual[:, j], predictions[k, :, j]),
                                     prediction_shift_rmse=float(np.sqrt(np.mean((predictions[k, :, j] - reference[:, j]) ** 2))),
                                     n_test=len(actual)))
            np.savez_compressed(OUT / f'{model}_{subject}_predictions.npz', conditions=np.array([p.name for p in folders]),
                                frame=np.concatenate(frame_parts), fold=np.concatenate(fold_parts), roi_names=rois,
                                actual=actual, reference=reference, perturbed=predictions)
            print('Scored:', model, subject, flush=True)

scores = pd.DataFrame(rows)
assert len(scores) == 20 * 2 * 21 * 4
scores.to_csv(OUT / 'scores.csv', index=False)
if args.context_only:
    control = scores.loc[scores.model.eq('G')]
    assert np.allclose(control.paired_loss, 0, rtol=0, atol=1e-12)
    assert (control.prediction_shift_rmse == 0).all()
pd.DataFrame(checks).to_csv(OUT / 'reference_reproduction_checks.csv', index=False)
# Average seeds within each participant before participant-level summaries.
participant = scores.groupby(['model', 'subject', 'roi', 'kind', 'rate'], as_index=False)[
    ['reference_r2', 'perturbed_r2', 'paired_loss', 'prediction_shift_rmse']].mean()
participant.to_csv(OUT / 'participant_seed_means.csv', index=False)
summary = participant.groupby(['model', 'roi', 'kind', 'rate']).agg(
    n=('subject', 'size'), median_paired_loss=('paired_loss', 'median'),
    mean_paired_loss=('paired_loss', 'mean'), positive_loss_count=('paired_loss', lambda x: int((x > 0).sum())),
    median_prediction_shift_rmse=('prediction_shift_rmse', 'median'))
summary.to_csv(OUT / 'summary.csv')
print('\n=== Seed-averaged participant results ===')
print(summary.round(6).to_string())
if args.context_only:
    print('\n=== Correct-target representation changes (mean over targets, then seeds) ===')
    print(condition_changes.groupby(['kind', 'rate'])[
        ['affected_fraction', 'mean_relative_l2', 'mean_cosine_distance', 'mean_glove_l2']
    ].mean().round(6).to_string())
    print('\nGloVe negative control passed: all prediction shifts and losses are zero.')
print('\nAll reference reproduction checks passed. No fitting or tuning performed.')
