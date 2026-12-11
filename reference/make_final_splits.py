from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
M2 = ROOT.parent / "preprocessing"
DEST = ROOT / "splits"
DEST.mkdir(exist_ok=True)
OUT = ROOT / "outputs"

N = 1040
BUFFER = 20
DELAYS = [2, 3, 4, 5]

words = json.loads(
    (M2 / "narratives_catalog/stimuli/gentle/tunnel/align.json")
    .read_text()
)["words"]
audit = pd.read_csv(M2 / "outputs/gpt2_token_alignment.csv")
frames = np.load(
    M2 / "data/processed/glove_reference.npz"
)["word_frames"]

a = np.load(M2 / "data/processed/acoustic_design.npz")
l = np.load(M2 / "data/processed/lexical_design.npz")
valid_delay = a["valid_delay"] & l["valid_delay"]

ends = np.array([w["endOffset"] for w in words])
first_word = np.searchsorted(
    ends,
    audit["context_start_character"].to_numpy(),
    side="right",
)

# For an untimed context-start word, use the preceding timed word
# as a conservative bound. This assumes chronological annotations.
timed = np.flatnonzero(frames >= 0)
assert np.all(np.diff(frames[timed]) >= 0), (
    "Non-chronological annotations require additional inspection."
)
previous_timed = np.maximum.accumulate(
    np.where(frames >= 0, np.arange(len(words)), -1)
)

# Earliest word frame used by each TR's GPT-2 representation.
context_start = np.arange(N)
for i in timed:
    previous = previous_timed[first_word[i]]
    earliest = frames[previous] if previous >= 0 else 0
    target = frames[i]
    context_start[target] = min(context_start[target], earliest)

# Conservative stimulus support for each BOLD row.
# The extra TR covers spectral-window edge effects.
support_start = np.maximum(0, np.arange(N) - max(DELAYS) - 1)
support_end = np.maximum(0, np.arange(N) - min(DELAYS) + 1)

for frame in range(max(DELAYS), N):
    for delay in DELAYS:
        source = frame - delay
        support_start[frame] = min(
            support_start[frame], context_start[source]
        )

def training_for(pool, heldout, calendar_block):
    # First apply the original 30-second neural-time buffer.
    train = pool[
        (pool < calendar_block.min() - BUFFER)
        | (pool > calendar_block.max() + BUFFER)
    ]

    # Then exclude overlap with held-out stimulus support.
    left = min(
        int(calendar_block.min()),
        int(support_start[heldout].min()),
    )
    right = max(
        int(calendar_block.max()),
        int(support_end[heldout].max()),
    )
    overlap = (
        (support_start[train] <= right)
        & (support_end[train] >= left)
    )
    train = train[~overlap]

    assert not np.intersect1d(train, heldout).size
    assert not np.any(
        (support_start[train] <= right)
        & (support_end[train] >= left)
    )
    return train

summary = []
outer_blocks = np.array_split(np.arange(N), 5)
inner_windows = np.array_split(np.arange(N), 3)

for path in sorted((M2 / "data/processed").glob(
    "sub-*_model_inputs.npz"
)):
    subject = path.name.split("_")[0]
    data = np.load(path)
    valid = (
        data["valid_motion"] & valid_delay
        & np.isfinite(data["Y"]).all(axis=1)
        & np.isfinite(data["C"]).all(axis=1)
    )
    pool = np.flatnonzero(valid)

    for fold, block in enumerate(outer_blocks, start=1):
        test = np.intersect1d(pool, block)
        train = training_for(pool, test, block)
        assert len(train) >= 100 and len(test) >= 20

        payload = {"train": train, "test": test}
        inner_sizes = []

        # Fixed calendar windows; censoring does not create new folds.
        for window in inner_windows:
            validation = np.intersect1d(train, window)
            if len(validation) < 20:
                continue
            inner_train = training_for(train, validation, window)
            if len(inner_train) < 100:
                continue

            index = len(inner_sizes)
            payload[f"inner_train_{index}"] = inner_train
            payload[f"inner_validation_{index}"] = validation
            inner_sizes.append((len(inner_train), len(validation)))

        assert len(inner_sizes) >= 2, (subject, fold, inner_sizes)
        payload["n_inner"] = np.array(len(inner_sizes))
        np.savez_compressed(
            DEST / f"{subject}_fold-{fold}.npz", **payload
        )

        summary.append({
            "subject": subject,
            "fold": fold,
            "n_train": len(train),
            "n_test": len(test),
            "n_inner": len(inner_sizes),
            "min_inner_train": min(x[0] for x in inner_sizes),
            "min_inner_validation": min(x[1] for x in inner_sizes),
        })

table = pd.DataFrame(summary)
table.to_csv(OUT / "final_split_summary.csv", index=False)
print(table.drop(columns="subject").describe().round(1).to_string())
print("\nInner-fold counts:")
print(table["n_inner"].value_counts().sort_index().to_string())
print("\nAll saved splits passed stimulus-support separation checks.")