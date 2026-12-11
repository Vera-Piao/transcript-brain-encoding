"""Independent checks of completed manifests, feature changes and prediction scores."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
M2=ROOT.parent/'preprocessing';M3=ROOT.parent/'reference'
OUT=ROOT/'outputs'
design=json.loads((ROOT/'design.json').read_text())
refg=np.load(M2/'data/processed/glove_reference.npz')
reft=np.load(M2/'data/processed/gpt2_reference.npz')
feature_rows=[]
for seed in range(5):
    old=json.loads((M3/f'outputs/formal_corruptions/random_15pct_seed{seed}/manifest.json').read_text())
    previous=set(old['changed_indices'])
    previous_seq=old['word_sequence']
    for label in ['30pct','50pct','75pct','maxpct']:
        folder=OUT/f'corruptions/random_{label}_seed{seed}'
        m=json.loads((folder/'manifest.json').read_text())
        changed=set(m['changed_indices'])
        assert previous<=changed
        assert all(m['word_sequence'][i]==previous_seq[i] for i in previous)
        assert m['substitutions']==len(changed) and m['eligible_positions']==2912
        assert all(m['word_sequence'][i]!=old['word_sequence'][i] for i in changed-set(old['changed_indices']))
        meta=json.loads((folder/'embedding_metadata.json').read_text())
        assert meta['manifest_sha256']==hashlib.sha256((folder/'manifest.json').read_bytes()).hexdigest()
        assert meta['device']=='mps' and meta['hidden_state_index']==8 and meta['context_tokens']==32
        assert meta['unchanged_window_max_difference']==0
        assert meta['extraction_script_sha256']==hashlib.sha256((ROOT/'build_high_embeddings.py').read_bytes()).hexdigest()
        assert m['design_sha256']==hashlib.sha256((ROOT/'design.json').read_bytes()).hexdigest()
        for name,ref in [('glove',refg),('gpt2',reft)]:
            with np.load(folder/f'{name}_perturbed.npz') as p:
                assert np.array_equal(p['word_frames'],ref['word_frames'])
                word_changed=np.any(p['word_vectors']!=ref['word_vectors'],axis=1)
                allowed=changed if name=='glove' else set(m['affected_indices'])
                assert not set(np.flatnonzero(word_changed))-allowed
                assert set(np.flatnonzero(word_changed))==allowed
                delta=p['tr_vectors'].astype(float)-ref['tr_vectors']
                relative=np.linalg.norm(delta)/np.linalg.norm(ref['tr_vectors'])
                feature_rows.append(dict(condition=m['condition'],seed=seed,rate=m['actual_eligible_rate'],model=name,
                    changed_word_vectors=int(word_changed.sum()),expected_changed_word_vectors=len(allowed),
                    changed_tr_vectors=int(np.any(delta!=0,axis=1).sum()),relative_tr_frobenius_change=float(relative),
                    original_control_max_difference=meta['unchanged_window_max_difference']))
        previous=changed;previous_seq=m['word_sequence']
pd.DataFrame(feature_rows).to_csv(OUT/'feature_change_verification.csv',index=False)

scores=pd.read_csv(OUT/'evaluation/scores.csv')
assert len(scores)==3360 and not scores.duplicated(['model','subject','roi','condition']).any()
max_error=0.;max_relative_error=0.
for path in sorted((OUT/'evaluation').glob('*_predictions.npz')):
    model,subject=path.stem.split('_')[:2]
    p=np.load(path)
    actual,ref,pert=p['actual'],p['reference'],p['perturbed']
    den=p['denominator']
    sse_ref=np.square(actual-ref).sum(axis=0)
    sse=np.square(actual[None]-pert).sum(axis=1)
    loss=(sse-sse_ref)/den
    rel=(sse-sse_ref)/sse_ref
    for i,condition in enumerate(p['conditions']):
        for j,roi in enumerate(p['roi_names']):
            row=scores[(scores.model==model)&(scores.subject==subject)&(scores.condition==condition)&(scores.roi==roi)].iloc[0]
            max_error=max(max_error,abs(row.paired_loss-loss[i,j]))
            max_relative_error=max(max_relative_error,abs(row.relative_mse_increase-rel[i,j]))
    # Independent equality of held-out BOLD and frames with the old evaluation.
    old=np.load(M3/f'outputs/formal_evaluation/{model}_{subject}_predictions.npz')
    assert np.array_equal(p['frame'],old['frame']) and np.array_equal(p['fold'],old['fold'])
    assert np.array_equal(actual,old['actual'])
    assert np.allclose(ref,old['reference'],rtol=1e-7,atol=1e-7)
assert max_error<1e-12 and max_relative_error<1e-12
reproduction=pd.read_csv(OUT/'evaluation/reference_reproduction_checks.csv')
assert len(reproduction)==210
summary=dict(conditions=20,seeds=5,models=['G','T'],participants=21,
    source_device='MPS FP32',original_extraction_controls_all_exact=True,
    all_manifest_nesting_passed=True,all_feature_change_counts_match=True,
    all_old_test_frames_and_bold_identical=True,reference_folds=210,
    max_reference_prediction_difference=float(reproduction.max_difference.max()),
    max_independent_loss_error=float(max_error),max_independent_relative_mse_error=float(max_relative_error),
    maximum_eligible_fraction=1.0,maximum_timed_word_fraction=2912/3309,
    design_sha256=hashlib.sha256((ROOT/'design.json').read_bytes()).hexdigest())
(OUT/'verification.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
print('\nFeature changes by rate:')
print(pd.DataFrame(feature_rows).groupby(['model','rate'])[['changed_word_vectors','changed_tr_vectors','relative_tr_frobenius_change']].mean().round(6).to_string())
