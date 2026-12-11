"""Download a pinned Qwen checkpoint and smoke-test hidden states on MPS.
No story feature extraction, PCA, or encoding-model training is performed.
"""
from pathlib import Path
import json
import time
from importlib.metadata import version
import torch
from huggingface_hub import HfApi, snapshot_download
from transformers import AutoConfig, AutoTokenizer, AutoModel

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs'
CACHE = ROOT / 'models/huggingface'
OUT.mkdir(exist_ok=True, parents=True)
CACHE.mkdir(exist_ok=True, parents=True)
MODEL = 'Qwen/Qwen3-1.7B-Base'
PIN = OUT / 'qwen_model_pin.json'
assert torch.backends.mps.is_available(), 'Activate the verified environment with MPS support.'
if PIN.exists():
    pin = json.loads(PIN.read_text())
    assert pin['model'] == MODEL
    revision = pin['revision']
else:
    print('Resolving model revision...', flush=True)
    revision = HfApi().model_info(MODEL).sha
    assert revision and len(revision) == 40
    PIN.write_text(json.dumps(dict(model=MODEL, revision=revision), indent=2)+'\n')
print('Model:', MODEL, flush=True)
print('Pinned revision:', revision, flush=True)
print('Downloading checkpoint files; existing cached content will be reused.', flush=True)
path = snapshot_download(
    repo_id=MODEL, revision=revision, cache_dir=str(CACHE),
    allow_patterns=['*.json', '*.safetensors', '*.model', 'merges.txt', 'vocab.txt', 'vocab.json', '*.tiktoken'],
)
config = AutoConfig.from_pretrained(path, local_files_only=True)
tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=True)
assert tokenizer.is_fast
print('Layers:', config.num_hidden_layers, 'Hidden size:', config.hidden_size, flush=True)
print('Loading backbone in FP16 on MPS...', flush=True)
start = time.perf_counter()
model = AutoModel.from_pretrained(path, local_files_only=True, dtype=torch.float16,
                                  use_safetensors=True, attn_implementation='eager')
model.eval()
model.requires_grad_(False)
model.to('mps')
print('Load seconds:', round(time.perf_counter()-start, 2), flush=True)
assert next(model.parameters()).dtype == torch.float16

# Plain text only: no chat template, no generation, and no fine-tuning.
texts = ['He entered the kitchen and sat on the chair.',
         'The listener heard a story about a journey through an unfamiliar city.']
sequences = [tokenizer.encode(t, add_special_tokens=False)[-32:] for t in texts]
assert all(0 < len(s) <= 32 for s in sequences)
pad_id = tokenizer.pad_token_id
if pad_id is None:
    pad_id = tokenizer.eos_token_id
assert pad_id is not None

def forward(seqs):
    ids = torch.full((len(seqs), max(map(len, seqs))), pad_id, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for j, sequence in enumerate(seqs):
        ids[j, :len(sequence)] = torch.tensor(sequence)
        mask[j, :len(sequence)] = 1
    with torch.inference_mode():
        result = model(input_ids=ids.to('mps'), attention_mask=mask.to('mps'),
                       output_hidden_states=True, use_cache=False, return_dict=True)
        assert len(result.hidden_states) == config.num_hidden_layers + 1
        # This middle-layer probe checks access, not the final experimental layer choice.
        probe_index = config.num_hidden_layers // 2
        vectors = result.hidden_states[probe_index][
            torch.arange(len(seqs), device='mps'),
            torch.tensor([len(s)-1 for s in seqs], device='mps')-0,
        ].float().cpu()
    torch.mps.synchronize()
    assert torch.isfinite(vectors).all()
    return vectors

print('Checking hidden-state extraction...', flush=True)
start = time.perf_counter()
first = forward(sequences)
second = forward(sequences)
single = forward([sequences[0]])
repeat_difference = float((first-second).abs().max())
padding_difference = float((first[0]-single[0]).abs().max())
# FP16 kernels may have small numerical batch-shape differences.
repeat_ok = bool(torch.allclose(first, second, rtol=1e-3, atol=1e-3))
padding_ok = bool(torch.allclose(first[0], single[0], rtol=5e-3, atol=5e-3))
report = dict(model=MODEL, revision=revision, local_snapshot=str(path),
              n_layers=config.num_hidden_layers, hidden_size=config.hidden_size,
              probe_hidden_state_index=config.num_hidden_layers//2,
              probe_vector_shape=list(first.shape), token_lengths=list(map(len,sequences)),
              device='mps', dtype='float16', attention_implementation='eager',
              repeat_max_absolute_difference=repeat_difference, repeat_check_passed=repeat_ok,
              single_vs_padded_batch_max_absolute_difference=padding_difference,
              padding_check_passed=padding_ok, test_seconds=round(time.perf_counter()-start,2),
              mps_allocated_gib=round(torch.mps.current_allocated_memory()/2**30,3),
              mps_driver_allocated_gib=round(torch.mps.driver_allocated_memory()/2**30,3),
              versions={p:version(p) for p in ['torch','transformers','huggingface-hub','safetensors']},
              notes='Tiny synthetic-text smoke test only. Experimental hidden layer and context policy are not selected by this test.')
(OUT / 'qwen_smoke_test.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2), flush=True)
assert repeat_ok, 'Repeat reproducibility check failed; inspect before proceeding.'
assert padding_ok, 'Batch/padding check failed; inspect before proceeding.'
print('\nQwen smoke test passed. No story features extracted and no encoder trained.', flush=True)
