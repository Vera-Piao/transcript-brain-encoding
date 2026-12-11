from pathlib import Path
import json
import unicodedata
import numpy as np
import pandas as pd
import re

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/processed"
OUT = ROOT / "outputs"
ALIGN = ROOT / "narratives_catalog/stimuli/gentle/tunnel/align.json"
GLOVE = ROOT / "models/glove/glove.6B.300d.txt"

words = json.loads(ALIGN.read_text())["words"]
N, TR, ONSET, DIM = 1040, 1.5, 3.0, 300

def normalize(text):
    return unicodedata.normalize(
        "NFKC", text
    ).replace("’", "'").lower()

tokens = [normalize(w.get("word", "")) for w in words]
def contraction_parts(token):
    match = re.fullmatch(r"(.+)(n't|'s|'re|'ve|'ll|'d|'m)", token)
    if match is None:
        return [token]

    stem, suffix = match.groups()
    if suffix == "n't":
        stem = {"ca": "can", "wo": "will", "sha": "shall"}.get(
            stem, stem
        )
    return [stem, suffix]

parts = [contraction_parts(token) for token in tokens]
needed = set(tokens)
needed.update(part for pieces in parts for part in pieces)
lookup = {}

# Read the file sequentially, retaining only story vocabulary.
print("Reading required GloVe vectors...", flush=True)
with GLOVE.open(encoding="utf-8") as f:
    for line in f:
        token, _, values = line.rstrip().partition(" ")
        if token in needed:
            vector = np.fromstring(values, sep=" ", dtype=np.float32)
            if vector.shape != (DIM,) or not np.isfinite(vector).all():
                raise ValueError(f"Invalid vector: {token}")
            lookup[token] = vector
        if len(lookup) == len(needed):
            break

vectors = np.zeros((len(words), DIM), dtype=np.float32)
frames = np.full(len(words), -1, dtype=int)
known = np.zeros(len(words), dtype=bool)

for i, (word, token) in enumerate(zip(words, tokens)):
    if token in lookup:
        vectors[i] = lookup[token]
        known[i] = True
    elif len(parts[i]) > 1 and all(p in lookup for p in parts[i]):
        vectors[i] = np.mean(
            [lookup[p] for p in parts[i]], axis=0
        )
        known[i] = True

    start, end = word.get("start"), word.get("end")
    if (
        start is not None and end is not None
        and np.isfinite(start) and np.isfinite(end)
        and start >= 0 and end > start
    ):
        frame = int(np.floor((start + ONSET) / TR))
        if not 0 <= frame < N:
            raise ValueError(f"Word outside scan: {i}")
        frames[i] = frame

timed = frames >= 0

# Average over all timed word positions, including zero-vector OOVs.
# This keeps the aggregation denominator independent of coverage.
features = np.zeros((N, DIM), dtype=np.float32)
counts = np.zeros(N, dtype=int)
for i in np.flatnonzero(timed):
    features[frames[i]] += vectors[i]
    counts[frames[i]] += 1

np.divide(
    features,
    counts[:, None],
    out=features,
    where=counts[:, None] > 0,
)

audit = pd.DataFrame({
    "word_index": np.arange(len(words)),
    "word_original": [w.get("word", "") for w in words],
    "normalized_word": tokens,
    "valid_timing": timed,
    "frame": frames,
    "glove_available": known,
})

audit["vector_source"] = [
    "exact" if token in lookup
    else "contraction_mean" if known[i]
    else "zero_oov"
    for i, token in enumerate(tokens)
]
print("\nVector sources:")
print(audit["vector_source"].value_counts().to_string())

audit.to_csv(OUT / "glove_coverage.csv", index=False)

np.savez_compressed(
    DATA / "glove_reference.npz",
    word_vectors=vectors,
    word_frames=frames,
    word_known=known,
    tr_vectors=features,
    tr_word_counts=counts,
    tokens=np.array(tokens),
)

print("\n=== GloVe coverage ===")
print("Total word positions:", len(words))
print("Unique normalized words:", len(set(tokens)))
print("Exact known unique words:",
      sum(token in lookup for token in set(tokens)))
print("All-position coverage (%):", round(100 * known.mean(), 2))
print(
    "Timed-position coverage (%):",
    round(100 * known[timed].mean(), 2),
)
print("Timed positions:", int(timed.sum()))
print("TR-level vectors:", features.shape)
print("\nMost frequent timed OOV words:")
print(
    audit.loc[timed & ~known, "normalized_word"]
    .value_counts().head(15).to_string()
)
print("\nSaved glove_reference.npz. No PCA fitted.")