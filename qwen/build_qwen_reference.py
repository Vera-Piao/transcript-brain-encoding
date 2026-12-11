"""Extract pinned Qwen reference states with unpadded single-window inference."""
from pathlib import Path
import hashlib
import json
import time
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel

ROOT = Path(__file__).resolve().parent
M2 = ROOT.parent / 'preprocessing'
OUT = ROOT / 'outputs'
DATA = ROOT / 'data/processed'
DATA.mkdir(parents=True, exist_ok=True)
config = json.loads((OUT / 'qwen_reference_configuration.json').read_text())
from model_paths import checkpoint_record
config['local_snapshot'] = checkpoint_record()['local_snapshot']
assert config['split_audit_passed'] and config['extraction_batch_size'] == 1 and not config['padding']
assert config['hidden_state_index'] == 19 and config['context_tokens_including_target'] == 32
assert torch.backends.mps.is_available()
reference = json.loads((M2 / 'narratives_catalog/stimuli/gentle/tunnel/align.json').read_text())
assert hashlib.sha256(reference['transcript'].encode()).hexdigest() == config['transcript_sha256']
alignment = pd.read_csv(OUT / 'qwen_token_alignment.csv')
with np.load(OUT / 'qwen_reference_tokenization.npz') as source:
    ids = source['input_ids'].copy()
    last = source['target_last_token'].copy()
assert np.array_equal(last, alignment.target_last_token)
assert len(last) == len(reference['words']) == 3435
# Verify the pinned tokenizer reproduces the audited tokenization.
tokenizer = AutoTokenizer.from_pretrained(config['local_snapshot'], local_files_only=True, use_fast=True)
assert np.array_equal(tokenizer.encode(reference['transcript'],add_special_tokens=False),ids)
with np.load(M2 / 'data/processed/glove_reference.npz') as source:
    frames = source['word_frames'].copy()
    expected_counts = source['tr_word_counts'].copy()
model = AutoModel.from_pretrained(config['local_snapshot'], local_files_only=True,
                                  dtype=torch.float16, use_safetensors=True, attn_implementation='eager')
model.eval()
model.requires_grad_(False)
model.to('mps')
assert model.config.num_hidden_layers == 28 and model.config.hidden_size == 2048

def extract(i):
    end = int(last[i])+1
    sequence = ids[max(0,end-32):end]
    assert 0 < len(sequence) <= 32
    inputs = torch.tensor(sequence[None],dtype=torch.long,device='mps')
    with torch.inference_mode():
        result = model(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                       output_hidden_states=True, use_cache=False, return_dict=True)
        vector = result.hidden_states[19][0,-1].float().cpu().numpy().copy()
    assert vector.shape == (2048,) and np.isfinite(vector).all()
    return vector

# Resume only a checkpoint made with exactly the same configuration/token alignment.
identity = hashlib.sha256((json.dumps(config,sort_keys=True)+hashlib.sha256(ids.tobytes()).hexdigest()).encode()).hexdigest()
checkpoint = DATA / 'qwen_reference_partial.npz'
vectors = np.zeros((len(last),2048),dtype=np.float32)
completed = np.zeros(len(last),dtype=bool)
if checkpoint.exists():
    with np.load(checkpoint) as source:
        assert str(source['identity'].item()) == identity, 'Checkpoint settings differ; inspect before replacing.'
        vectors[:] = source['word_vectors']
        completed[:] = source['completed']
    print('Resuming completed words:',int(completed.sum()),flush=True)

def save_checkpoint():
    temporary = checkpoint.with_name('qwen_reference_partial.tmp.npz')
    np.savez_compressed(temporary,word_vectors=vectors,completed=completed,identity=np.array(identity))
    temporary.replace(checkpoint)

start = time.perf_counter()
for i in range(len(last)):
    if not completed[i]:
        vectors[i] = extract(i)
        completed[i] = True
    if (i+1)%200 == 0 or i+1 == len(last):
        save_checkpoint()
        print(f'Words: {i+1}/{len(last)}; elapsed this run: {time.perf_counter()-start:.1f}s',flush=True)
assert completed.all() and np.isfinite(vectors).all()
# Re-extract spread-out windows to verify both fresh and resumed output consistency.
controls = np.unique(np.linspace(0,len(last)-1,8).astype(int))
control_differences = []
for i in controls:
    value = extract(int(i))
    difference = float(np.max(np.abs(value-vectors[i])))
    assert np.allclose(value,vectors[i],rtol=1e-3,atol=1e-3), f'Repeat check failed for word {i}'
    control_differences.append(difference)
tr_vectors = np.zeros((1040,2048),dtype=np.float32)
counts = np.zeros(1040,dtype=int)
assert len(frames) == len(last) and np.all(frames[frames>=0] < 1040)
for i in np.flatnonzero(frames>=0):
    tr_vectors[frames[i]] += vectors[i]
    counts[frames[i]] += 1
np.divide(tr_vectors,counts[:,None],out=tr_vectors,where=counts[:,None]>0)
assert np.array_equal(counts,expected_counts) and np.isfinite(tr_vectors).all()
destination = DATA / 'qwen_reference.npz'
np.savez_compressed(destination,word_vectors=vectors,tr_vectors=tr_vectors,
                    word_frames=frames,tr_word_counts=counts,identity=np.array(identity))
metadata = dict(config, word_vector_shape=list(vectors.shape),tr_vector_shape=list(tr_vectors.shape),
                timed_positions=int((frames>=0).sum()),same_tr_word_counts_as_glove=True,
                extraction_identity=identity,repeat_control_indices=controls.tolist(),
                repeat_control_max_difference=max(control_differences),
                seconds_this_run=round(time.perf_counter()-start,2),
                no_pca_fitted=True,no_encoder_fitted=True,no_model_finetuning=True)
(OUT / 'qwen_extraction_metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
print('\n=== Qwen reference extraction complete ===')
print('Word vectors:',vectors.shape)
print('TR vectors:',tr_vectors.shape)
print('Timed positions:',int((frames>=0).sum()))
print('Same TR word counts as GloVe:',np.array_equal(counts,expected_counts))
print('Repeat-control maximum difference:',max(control_differences))
print('Saved:',destination)
print('No PCA, standardization, or encoding model fitted. No fine-tuning.')
