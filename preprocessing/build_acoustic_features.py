from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import wavfile
from scipy.signal import resample_poly, spectrogram

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
PROCESSED = ROOT / "data/processed"

# Use the audio retrieved by scripts/prepare_data.py.
audio_path = (
    ROOT / "data/raw"
    / "stimuli/tunnel_audio.wav"
)
sr, audio = wavfile.read(audio_path)

if np.issubdtype(audio.dtype, np.integer):
    info = np.iinfo(audio.dtype)
    if info.min == 0:
        midpoint = (info.max + 1) / 2
        audio = (audio.astype(np.float64) - midpoint) / midpoint
    else:
        audio = audio.astype(np.float64) / max(
            abs(int(info.min)), abs(int(info.max))
        )
else:
    audio = audio.astype(np.float64)

if audio.ndim == 2:
    audio = audio.mean(axis=1)
assert np.isfinite(audio).all()

# Resample once for efficient spectral feature extraction.
from math import gcd
target_sr = 16000
factor = gcd(sr, target_sr)
audio = resample_poly(audio, target_sr // factor, sr // factor)
sr = target_sr

# 25-ms Hann windows, 10-ms step.
frequencies, times, power = spectrogram(
    audio,
    fs=sr,
    window="hann",
    nperseg=400,
    noverlap=240,
    nfft=512,
    detrend=False,
    scaling="density",
    mode="psd",
)

def hz_to_mel(hz):
    return 2595 * np.log10(1 + np.asarray(hz) / 700)

def mel_to_hz(mel):
    return 700 * (10 ** (np.asarray(mel) / 2595) - 1)

# Eight triangular filters between 80 and 7600 Hz.
edges = mel_to_hz(
    np.linspace(hz_to_mel(80), hz_to_mel(7600), 10)
)
filters = []
for left, center, right in zip(edges[:-2], edges[1:-1], edges[2:]):
    rising = (frequencies - left) / (center - left)
    falling = (right - frequencies) / (right - center)
    filters.append(np.maximum(0, np.minimum(rising, falling)))

filters = np.asarray(filters)
band_energy = filters @ power * (frequencies[1] - frequencies[0])

TR = 1.5
ONSET = 3.0
N_FRAMES = 1040
EPS = 1e-10
duration = len(audio) / sr

features = np.zeros((N_FRAMES, 9), dtype=np.float64)
coverage = np.zeros(N_FRAMES)

for frame in range(N_FRAMES):
    start = frame * TR - ONSET
    end = start + TR
    clipped_start = max(0.0, start)
    clipped_end = min(duration, end)

    if clipped_end > clipped_start:
        coverage[frame] = (clipped_end - clipped_start) / TR
        a = int(round(clipped_start * sr))
        b = min(len(audio), int(round(clipped_end * sr)))
        rms = np.sqrt(np.mean(audio[a:b] ** 2))
    else:
        rms = 0.0

    selected = (times >= start) & (times < end)
    energy = (
        band_energy[:, selected].mean(axis=1)
        if selected.any() else np.zeros(8)
    )
    features[frame, 0] = np.log(max(rms, EPS))
    features[frame, 1:] = np.log(np.maximum(energy, EPS))

names = ["log_rms"] + [f"log_mel_{i}" for i in range(1, 9)]
table = pd.DataFrame(features, columns=names)
table.insert(0, "scan_time_seconds", np.arange(N_FRAMES) * TR)
table.insert(0, "frame", np.arange(N_FRAMES))
table["audio_coverage_fraction"] = coverage
table.to_csv(PROCESSED / "acoustic_features.csv", index=False)

# At BOLD frame t, use stimulus features from t-2 ... t-5.
delays = [2, 3, 4, 5]
lagged = np.full((N_FRAMES, len(delays) * 9), np.nan)
lag_names = []

for j, delay in enumerate(delays):
    lagged[delay:, j * 9:(j + 1) * 9] = features[:-delay]
    lag_names.extend([f"{name}_lag{delay}" for name in names])

valid_delay = np.isfinite(lagged).all(axis=1)
assert np.isfinite(features).all()

np.savez_compressed(
    PROCESSED / "acoustic_design.npz",
    X=lagged,
    valid_delay=valid_delay,
    feature_names=np.array(lag_names),
    delays=np.array(delays),
)

print("Audio duration after resampling:", round(duration, 3), "seconds")
print("Acoustic features:", features.shape)
print("Delayed design matrix:", lagged.shape)
print("Frames with complete delay history:", int(valid_delay.sum()))
print("Audio-overlapping intervals:", int((coverage > 0).sum()))
print("No standardization fitted.")
print("\nFeature statistics:")
print(table[names].agg(["min", "mean", "max"]).round(3).to_string())