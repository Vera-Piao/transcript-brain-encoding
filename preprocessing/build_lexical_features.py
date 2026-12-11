from pathlib import Path
import json
import unicodedata
import numpy as np
import pandas as pd
from wordfreq import zipf_frequency
from importlib.metadata import version

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/processed"
OUT = ROOT / "outputs"
path = ROOT / "narratives_catalog/stimuli/gentle/tunnel/align.json"

words = json.loads(path.read_text())["words"]
N, TR, ONSET = 1040, 1.5, 3.0

counts = np.zeros(N)
phone_counts = np.zeros(N)
length_sum = np.zeros(N)
frequency_sum = np.zeros(N)
audit = []

for index, word in enumerate(words):
    text = unicodedata.normalize(
        "NFKC", word.get("word", "")
    ).replace("’", "'").lower()

    start = word.get("start")
    end = word.get("end")
    valid = (
        start is not None and end is not None
        and np.isfinite(start) and np.isfinite(end)
        and start >= 0 and end > start
    )

    row = {
        "word_index": index,
        "word": text,
        "valid_timing": valid,
        "unknown_alignment": word.get("alignedWord") == "<unk>",
    }

    if valid:
        frame = int(np.floor((start + ONSET) / TR))
        if not 0 <= frame < N:
            raise ValueError(f"Word outside scan: {index}")

        length = sum(character.isalpha() for character in text)
        frequency = zipf_frequency(text, "en")
        counts[frame] += 1
        length_sum[frame] += length
        frequency_sum[frame] += frequency
        row.update({
            "frame": frame,
            "word_length": length,
            "zipf_frequency": frequency,
        })

        # Phone starts are word onset plus cumulative phone durations.
        elapsed = 0.0
        for phone in word.get("phones", []):
            duration = float(phone["duration"])
            if not np.isfinite(duration) or duration < 0:
                raise ValueError(f"Invalid phone duration: {index}")

            name = phone["phone"].split("_")[0].lower()
            phone_frame = int(np.floor(
                (start + elapsed + ONSET) / TR
            ))
            if (
                name not in {"sil", "sp", "spn", "<unk>"}
                and 0 <= phone_frame < N
            ):
                phone_counts[phone_frame] += 1
            elapsed += duration

    audit.append(row)

mean_length = np.divide(
    length_sum, counts,
    out=np.zeros(N), where=counts > 0,
)
mean_frequency = np.divide(
    frequency_sum, counts,
    out=np.zeros(N), where=counts > 0,
)

names = [
    "word_onset_count", "phoneme_onset_count",
    "mean_word_length", "mean_zipf_frequency",
]
features = np.column_stack([
    counts, phone_counts, mean_length, mean_frequency
])
assert np.isfinite(features).all()

table = pd.DataFrame(features, columns=names)
table.insert(0, "frame", np.arange(N))
table.to_csv(DATA / "lexical_features.csv", index=False)
pd.DataFrame(audit).to_csv(OUT / "lexical_word_audit.csv", index=False)

delays = [2, 3, 4, 5]
lagged = np.full((N, 4 * len(delays)), np.nan)
lag_names = []
for j, delay in enumerate(delays):
    lagged[delay:, j * 4:(j + 1) * 4] = features[:-delay]
    lag_names.extend([f"{name}_lag{delay}" for name in names])

np.savez_compressed(
    DATA / "lexical_design.npz",
    X=lagged,
    valid_delay=np.isfinite(lagged).all(axis=1),
    feature_names=np.array(lag_names),
)

print("wordfreq version:", version("wordfreq"))
print("Total transcript words:", len(words))
print("Timed word onsets:", int(counts.sum()))
print("Timed non-silence phoneme onsets:", int(phone_counts.sum()))
print("TR intervals with timed words:", int((counts > 0).sum()))
print("Lexical features:", features.shape)
print("Delayed lexical design:", lagged.shape)
print("\n", table[names].describe().round(3).to_string())
print("\nNo standardization fitted.")