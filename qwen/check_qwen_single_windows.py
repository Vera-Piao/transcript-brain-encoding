"""Check an unpadded batch-size-one extraction policy using cached weights only."""
from pathlib import Path
import json
import time
import torch
from transformers import AutoTokenizer, AutoModel

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs'
from model_paths import checkpoint_record
previous = checkpoint_record()
path = previous['local_snapshot']
historical_path = OUT / 'qwen_smoke_test.json'
historical = json.loads(historical_path.read_text()) if historical_path.exists() else {}
assert torch.backends.mps.is_available()
tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=True)
model = AutoModel.from_pretrained(path, local_files_only=True, dtype=torch.float16,
                                  use_safetensors=True, attn_implementation='eager')
model.eval()
model.requires_grad_(False)
model.to('mps')
texts = [
    'He entered the kitchen and sat on the chair.',
    'The listener heard a story about a journey through an unfamiliar city.',
    'Tonight we will listen to a story. The traveler walked through the city, crossed the river, and stopped near a house. He remembered the voices of the people he had met earlier that morning.',
]
sequences = [tokenizer.encode(t, add_special_tokens=False)[-32:] for t in texts]
assert len(sequences[-1]) == 32

def extract(sequence):
    ids = torch.tensor([sequence], dtype=torch.long, device='mps')
    # Every position is real; there are no padding positions or neighboring examples.
    with torch.inference_mode():
        output = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                       output_hidden_states=True, use_cache=False, return_dict=True)
        assert len(output.hidden_states) == 29
        states = torch.stack([s[0, -1].float().cpu() for s in output.hidden_states])
    torch.mps.synchronize()
    assert states.shape == (29, 2048) and torch.isfinite(states).all()
    return states

print('Checking batch-size-one windows, all hidden-state outputs...', flush=True)
start = time.perf_counter()
first = [extract(s) for s in sequences]
# Reverse the processing order to check that preceding calls do not change results.
second = [None] * len(sequences)
for i in reversed(range(len(sequences))):
    second[i] = extract(sequences[i])
rows = []
for i, (a, b) in enumerate(zip(first, second)):
    difference = (a-b).abs()
    row = dict(window=i, n_tokens=len(sequences[i]),
               max_difference_all_hidden_states=float(difference.max()),
               relative_l2_all_hidden_states=float(torch.linalg.vector_norm(a-b) / torch.linalg.vector_norm(a)),
               repeat_passed=bool(torch.allclose(a,b,rtol=1e-3,atol=1e-3)))
    rows.append(row)
    print(json.dumps(row), flush=True)
passed = all(r['repeat_passed'] for r in rows)
report = dict(model=previous['model'], revision=previous['revision'],
              local_snapshot=path, device='mps', dtype='float16',
              attention_implementation='eager', extraction_batch_size=1, padding=False,
              context_token_limit=32, all_hidden_state_outputs_checked=True,
              checks=rows, passed=passed, seconds=round(time.perf_counter()-start,2),
              previous_padding_check_passed=historical.get('padding_check_passed'),
              previous_padding_max_difference=historical.get('single_vs_padded_batch_max_absolute_difference'),
              limitation='Single-window repeatability does not establish FP16 accuracy against a higher-precision reference. Padded multi-example extraction remains unvalidated and must not be used.',
              experiment_layer_selected=False)
(OUT / 'qwen_single_window_check.json').write_text(json.dumps(report,indent=2)+'\n')
assert passed, 'Single-window repeatability failed; inspect before proceeding.'
print('\nSingle-window checks passed. Use batch size 1 with no padding.', flush=True)
print('The previous padded-batch discrepancy is retained in the record, not waived.')
print('No story features extracted and no encoder trained.')
