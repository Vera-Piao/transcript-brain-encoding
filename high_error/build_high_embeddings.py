"""Extract frozen embeddings. Run one condition first; --all resumes completed runs."""
from pathlib import Path
import argparse
import hashlib
import json
import unicodedata
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel

ROOT = Path(__file__).resolve().parent
M2 = ROOT.parent / 'preprocessing'
parser = argparse.ArgumentParser()
parser.add_argument('--condition', default='random_30pct_seed0')
parser.add_argument('--all', action='store_true')
parser.add_argument('--context-only', action='store_true',
                    help='Update protected-target vectors only; retain all non-target reference vectors.')
args = parser.parse_args()
MODE = 'protected_targets_only' if args.context_only else 'all_affected_words'
BASE = ROOT / 'outputs/corruptions'
folders = sorted(p.parent for p in BASE.glob('*/manifest.json')) if args.all else [BASE / args.condition]
assert folders
meta = json.loads((M2 / 'outputs/gpt2_extraction_metadata.json').read_text())
tokenizer = AutoTokenizer.from_pretrained(meta['model'], revision=meta['revision'], cache_dir=str(M2 / 'models/gpt2'), local_files_only=True, use_fast=True)
gref = np.load(M2 / 'data/processed/glove_reference.npz')
tref = np.load(M2 / 'data/processed/gpt2_reference.npz')
frames = gref['word_frames']
assert np.array_equal(frames, tref['word_frames'])

def normalize(word):
    return unicodedata.normalize('NFKC', word).replace('’', "'").lower()

pending = []
for folder in folders:
    manifest_path = folder / 'manifest.json'
    digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    marker = folder / 'embedding_metadata.json'
    if marker.exists() and all((folder / f'{name}_perturbed.npz').exists() for name in ('glove', 'gpt2')):
        saved = json.loads(marker.read_text())
        if (saved['manifest_sha256'] == digest and saved['model_revision'] == meta['revision']
                and saved.get('feature_update_mode', 'all_affected_words') == MODE):
            print('Already complete:', folder.name, flush=True)
            continue
    manifest = json.loads(manifest_path.read_text())
    assert manifest['full_text_token_audit_passed']
    assert hashlib.sha256(manifest['text'].encode()).hexdigest() == manifest['perturbed_transcript_sha256']
    assert manifest['reference_transcript_sha256'] == meta['transcript_sha256']
    if args.context_only:
        assert manifest['experiment'] == 'context_only_protected_targets'
        assert manifest['target_word_token_audit_passed']
        targets = set(manifest['protected_target_indices'])
        assert len(targets) == 300 and not targets.intersection(manifest['changed_indices'])
        assert set(manifest['affected_target_indices']) == targets.intersection(manifest['affected_indices'])
    pending.append((folder, manifest, digest))
if not pending:
    print('All requested conditions already complete.')
    raise SystemExit
needed = set() if args.context_only else {normalize(m['word_sequence'][i]) for _, m, _ in pending for i in m['changed_indices']}
lookup = {}
if needed:
    with (M2 / 'models/glove/glove.6B.300d.txt').open(encoding='utf-8') as handle:
        for line in handle:
            token, _, values = line.rstrip().partition(' ')
            if token in needed:
                lookup[token] = np.fromstring(values, sep=' ', dtype=np.float32)
            if len(lookup) == len(needed):
                break
assert needed <= lookup.keys()
model = AutoModel.from_pretrained(meta['model'], revision=meta['revision'], cache_dir=str(M2 / 'models/gpt2'), local_files_only=True, use_safetensors=True, attn_implementation='eager')
model.eval()
model.requires_grad_(False)
assert next(model.parameters()).dtype == torch.float32
device = torch.device(meta['device'])
assert device.type == 'mps' and torch.backends.mps.is_available(), 'Original MPS extraction requires host GPU access.'
model.to(device)

def extract(ids, last, indices):
    result = []
    with torch.inference_mode():
        for begin in range(0, len(indices), 16):
            batch = indices[begin:begin + 16]
            sequences = [ids[max(0, last[i] - 31):last[i] + 1] for i in batch]
            lengths = [len(s) for s in sequences]
            tokens = torch.full((len(batch), max(lengths)), tokenizer.eos_token_id, dtype=torch.long)
            mask = torch.zeros_like(tokens)
            for j, sequence in enumerate(sequences):
                tokens[j, :len(sequence)] = torch.tensor(sequence)
                mask[j, :len(sequence)] = 1
            output = model(input_ids=tokens.to(device), attention_mask=mask.to(device), output_hidden_states=True, use_cache=False, return_dict=True)
            selected = output.hidden_states[8][torch.arange(len(batch), device=device), torch.tensor(lengths, device=device) - 1]
            result.append(selected.float().cpu().numpy())
            if begin % 320 == 0:
                print(f'  GPT-2: {begin + len(batch)}/{len(indices)}', flush=True)
    return np.concatenate(result)

def aggregate(vectors):
    result = np.zeros((1040, vectors.shape[1]), dtype=np.float32)
    counts = np.zeros(1040, dtype=int)
    for i in np.flatnonzero(frames >= 0):
        result[frames[i]] += vectors[i]
        counts[frames[i]] += 1
    np.divide(result, counts[:, None], out=result, where=counts[:, None] > 0)
    assert np.array_equal(counts, gref['tr_word_counts'])
    return result

for folder, manifest, digest in pending:
    print('\nExtracting:', folder.name, flush=True)
    changed = np.asarray(manifest['changed_indices'], dtype=int)
    full_affected = np.asarray(manifest['affected_indices'], dtype=int)
    affected = np.asarray(manifest['affected_target_indices'] if args.context_only else manifest['affected_indices'], dtype=int)
    ids = tokenizer(manifest['text'], add_special_tokens=False)['input_ids']
    last = np.asarray(manifest['target_last_token'], dtype=int)
    gvectors = gref['word_vectors'].copy()
    if not args.context_only:
        for i in changed:
            vector = lookup[normalize(manifest['word_sequence'][i])]
            assert vector.shape == (300,)
            gvectors[i] = vector
    unchanged = np.setdiff1d(np.arange(len(frames)), changed)
    assert np.array_equal(gvectors[unchanged], gref['word_vectors'][unchanged])
    unaffected = np.setdiff1d(np.arange(len(frames)), full_affected)
    # At very high corruption every story window can be affected.
    # Always verify original-input extraction on fixed reference controls.
    reference_document = json.loads((M2 / 'narratives_catalog/stimuli/gentle/tunnel/align.json').read_text())
    reference_ids = tokenizer(reference_document['transcript'], add_special_tokens=False)['input_ids']
    controls = np.unique(np.linspace(0, len(frames)-1, 8).astype(int))
    control = extract(reference_ids, last, controls)
    control_difference = float(np.max(np.abs(control - tref['word_vectors'][controls])))
    print('  Unchanged-window maximum difference:', control_difference, flush=True)
    assert np.allclose(control, tref['word_vectors'][controls], rtol=1e-4, atol=1e-4)
    if len(unaffected):
        unaffected_controls = unaffected[np.unique(np.linspace(0, len(unaffected)-1, min(8,len(unaffected))).astype(int))]
        unchanged_control = extract(ids, last, unaffected_controls)
        assert np.allclose(unchanged_control, tref['word_vectors'][unaffected_controls], rtol=1e-4, atol=1e-4)
    tvectors = tref['word_vectors'].copy()
    if len(affected):
        tvectors[affected] = extract(ids, last, affected)
    if args.context_only:
        targets = np.asarray(manifest['protected_target_indices'], dtype=int)
        nontargets = np.setdiff1d(np.arange(len(frames)), targets)
        assert np.array_equal(tvectors[nontargets], tref['word_vectors'][nontargets])
        assert np.array_equal(gvectors, gref['word_vectors'])
        reference_targets = tref['word_vectors'][targets].astype(np.float64)
        perturbed_targets = tvectors[targets].astype(np.float64)
        distances = np.linalg.norm(perturbed_targets - reference_targets, axis=1)
        reference_norm = np.linalg.norm(reference_targets, axis=1)
        perturbed_norm = np.linalg.norm(perturbed_targets, axis=1)
        assert np.all(reference_norm > 0) and np.all(perturbed_norm > 0)
        cosine_distance = 1 - np.clip(np.sum(reference_targets * perturbed_targets, axis=1) / (reference_norm * perturbed_norm), -1, 1)
        cosine_distance[distances == 0] = 0
        np.savez_compressed(folder / 'target_representation_changes.npz',
                            target_indices=targets, affected=np.isin(targets, affected),
                            gpt2_l2=distances, gpt2_relative_l2=distances / reference_norm,
                            gpt2_cosine_distance=cosine_distance,
                            glove_l2=np.zeros(len(targets)))
        print(f'  Context-only audit: {len(targets)} correct targets; {len(affected)} affected; non-target vectors unchanged.', flush=True)
        print(f'  Target mean relative L2: {np.mean(distances / reference_norm):.6f}; mean cosine distance: {np.mean(cosine_distance):.6f}', flush=True)
    for name, vectors in [('glove', gvectors), ('gpt2', tvectors)]:
        assert np.isfinite(vectors).all()
        tr_vectors = aggregate(vectors)
        if args.context_only and name == 'glove':
            assert np.allclose(tr_vectors, gref['tr_vectors'], rtol=1e-6, atol=1e-6)
            tr_vectors = gref['tr_vectors'].copy()
        if args.context_only and name == 'gpt2':
            target_frames = np.unique(frames[targets])
            assert np.all(target_frames >= 0)
            other_frames = np.setdiff1d(np.arange(len(tr_vectors)), target_frames)
            assert np.allclose(tr_vectors[other_frames], tref['tr_vectors'][other_frames], rtol=1e-6, atol=1e-6)
            tr_vectors[other_frames] = tref['tr_vectors'][other_frames]
        np.savez_compressed(folder / f'{name}_perturbed.npz', word_vectors=vectors, tr_vectors=tr_vectors, word_frames=frames)
    metadata = dict(extraction_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), manifest_sha256=digest, model_revision=meta['revision'], hidden_state_index=8, context_tokens=32, device=str(device), torch_version=torch.__version__, unchanged_window_max_difference=control_difference, no_refitting=True, feature_update_mode=MODE)
    (folder / 'embedding_metadata.json').write_text(json.dumps(metadata, indent=2))
    print('Saved:', folder.name, flush=True)
print('\nFinished. No PCA, scaling, or encoding models refitted.')
