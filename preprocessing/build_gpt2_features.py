from pathlib import Path
import json
import hashlib
import unicodedata

import numpy as np
import pandas as pd
import torch
import transformers
from transformers import AutoConfig, AutoTokenizer, AutoModel
from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/processed"
OUT = ROOT / "outputs"
CACHE = ROOT / "models/gpt2"
CACHE.mkdir(parents=True, exist_ok=True)

MODEL_ID = "openai-community/gpt2"
LAYER = 8
CONTEXT = 32
BATCH = 16

source = ROOT / "narratives_catalog/stimuli/gentle/tunnel/align.json"
document = json.loads(source.read_text())
text = document["transcript"]
words = document["words"]

def normalize(s):
    return unicodedata.normalize(
        "NFKC", s
    ).replace("’", "'").lower()

# Verify that annotation character offsets match the actual text.
for i, word in enumerate(words):
    start, end = word["startOffset"], word["endOffset"]
    actual = text[start:end]
    if normalize(actual) != normalize(word["word"]):
        raise ValueError(
            f"Character-offset mismatch at word {i}: "
            f"{actual!r} vs {word['word']!r}"
        )

# Resolve one model revision and use it for tokenizer and weights.
print("Resolving GPT-2 model revision...", flush=True)
revision = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
if not revision:
    raise RuntimeError("Model repository returned no revision.")

print("Model revision:", revision, flush=True)

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_ID,
    revision=revision,
    cache_dir=str(CACHE),
    use_fast=True,
)
assert tokenizer.is_fast

print("Loading frozen GPT-2 weights...", flush=True)
model = AutoModel.from_pretrained(
    MODEL_ID,
    revision=revision,
    cache_dir=str(CACHE),
    use_safetensors=True,
    attn_implementation="eager",
)
model.eval()
model.requires_grad_(False)

device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)
model.to(device)
print("Device:", device, flush=True)

encoded = tokenizer(
    text,
    add_special_tokens=False,
    return_offsets_mapping=True,
)
ids = encoded["input_ids"]
offsets = np.array(encoded["offset_mapping"], dtype=int)

windows = []
audit = []

for i, word in enumerate(words):
    start, end = word["startOffset"], word["endOffset"]

    overlap = np.flatnonzero(
        (offsets[:, 0] < end) & (offsets[:, 1] > start)
    )
    if len(overlap) == 0:
        raise ValueError(f"No tokens for word {i}")

    last = int(overlap[-1])
    first = max(0, last + 1 - CONTEXT)

    # Do not include any token containing text after the target word.
    if offsets[last, 1] > end:
        raise ValueError(f"Token crosses target boundary at word {i}")
    if first > overlap[0]:
        raise ValueError(f"Target word exceeds context budget: {i}")

    sequence = ids[first:last + 1]
    windows.append(sequence)
    audit.append({
        "word_index": i,
        "word": word["word"],
        "target_token_count": len(overlap),
        "window_token_count": len(sequence),
        "context_start_character": int(offsets[first, 0]),
        "target_end_character": end,
        "target_last_token": last,
    })

vectors = np.empty(
    (len(words), model.config.hidden_size), dtype=np.float32
)
pad_id = tokenizer.eos_token_id

with torch.inference_mode():
    for begin in range(0, len(words), BATCH):
        sequences = windows[begin:begin + BATCH]
        lengths = [len(s) for s in sequences]
        width = max(lengths)

        input_ids = torch.full(
            (len(sequences), width), pad_id, dtype=torch.long
        )
        attention = torch.zeros_like(input_ids)

        for j, sequence in enumerate(sequences):
            input_ids[j, :len(sequence)] = torch.tensor(sequence)
            attention[j, :len(sequence)] = 1

        output = model(
            input_ids=input_ids.to(device),
            attention_mask=attention.to(device),
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        )
        hidden = output.hidden_states[LAYER]
        selected = hidden[
            torch.arange(len(sequences), device=device),
            torch.tensor(lengths, device=device) - 1,
        ]
        vectors[begin:begin + len(sequences)] = (
            selected.float().cpu().numpy()
        )

        if begin == 0 or (begin // BATCH) % 20 == 0:
            print(
                f"Extracted {begin + len(sequences)}/{len(words)} words",
                flush=True,
            )

assert np.isfinite(vectors).all()

# Exactly the same word-to-TR assignment used for GloVe.
glove = np.load(DATA / "glove_reference.npz")
frames = glove["word_frames"]
assert len(frames) == len(words)
assert np.array_equal(
    glove["tokens"],
    np.array([normalize(w["word"]) for w in words]),
)

tr_vectors = np.zeros((1040, vectors.shape[1]), dtype=np.float32)
counts = np.zeros(1040, dtype=int)

for i in np.flatnonzero(frames >= 0):
    tr_vectors[frames[i]] += vectors[i]
    counts[frames[i]] += 1

np.divide(
    tr_vectors, counts[:, None],
    out=tr_vectors,
    where=counts[:, None] > 0,
)
assert np.array_equal(counts, glove["tr_word_counts"])

np.savez_compressed(
    DATA / "gpt2_reference.npz",
    word_vectors=vectors,
    word_frames=frames,
    tr_vectors=tr_vectors,
    tr_word_counts=counts,
)
pd.DataFrame(audit).to_csv(
    OUT / "gpt2_token_alignment.csv", index=False
)

metadata = {
    "model": MODEL_ID,
    "revision": revision,
    "hidden_state_index": LAYER,
    "context_tokens_including_target": CONTEXT,
    "target_pooling": "last_subword",
    "device": str(device),
    "torch_version": torch.__version__,
    "transformers_version": transformers.__version__,
    "transcript_sha256": hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest(),
}
(OUT / "gpt2_extraction_metadata.json").write_text(
    json.dumps(metadata, indent=2)
)

print("\n=== GPT-2 extraction complete ===")
print("Word vectors:", vectors.shape)
print("TR vectors:", tr_vectors.shape)
print("Timed positions:", int((frames >= 0).sum()))
print("Same TR word counts as GloVe: True")
print("Model revision:", revision)
print("No PCA fitted. No model fine-tuning.")