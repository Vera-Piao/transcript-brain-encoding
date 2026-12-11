from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
PROCESSED = ROOT / "data/processed"
CONFOUNDS = ROOT / "narratives_catalog/derivatives/fmriprep"
OUT = ROOT / "outputs"

ROIS = ["left_pMTG", "left_AG", "left_Heschl", "right_Heschl"]
motion = [
    "trans_x", "trans_y", "trans_z",
    "rot_x", "rot_y", "rot_z",
]
motion_columns = [
    name + suffix
    for name in motion
    for suffix in [
        "", "_derivative1", "_power2", "_derivative1_power2"
    ]
]

summary = []
files = sorted(PROCESSED.glob("sub-*_roi_preproc_timeseries.csv"))
assert len(files) == 21, f"Expected 21 files, found {len(files)}"

for path in files:
    subject = path.name.split("_")[0]
    signals = pd.read_csv(path)
    conf = pd.read_csv(
        CONFOUNDS / subject / "func"
        / f"{subject}_task-tunnel_desc-confounds_regressors.tsv",
        sep="\t",
    )

    assert len(signals) == len(conf) == 1040
    assert np.array_equal(signals["frame"], np.arange(1040))
    assert np.allclose(signals["scan_time_seconds"],
                       np.arange(1040) * 1.5)

    Y = signals[ROIS].to_numpy(dtype=np.float64)
    assert np.isfinite(Y).all(), subject

    columns = (
        motion_columns
        + ["white_matter", "csf"]
        + [name for name in conf.columns if name.startswith("cosine")]
    )
    C = conf[columns].apply(pd.to_numeric, errors="coerce")

    # First-frame derivative values are undefined.
    # Only replace those expected boundary values.
    missing = ~np.isfinite(C.to_numpy())
    allowed = np.zeros_like(missing)
    for j, name in enumerate(columns):
        if "_derivative1" in name:
            allowed[0, j] = True
    if np.any(missing & ~allowed):
        raise ValueError(f"{subject}: unexpected missing nuisance values")
    C = C.fillna(0.0).to_numpy(dtype=np.float64)

    fd = pd.to_numeric(
        conf["framewise_displacement"], errors="coerce"
    ).to_numpy()
    assert np.isfinite(fd[1:]).all(), subject

    flagged = np.isfinite(fd) & (fd > 0.5)
    expanded = flagged.copy()
    for frame in np.flatnonzero(flagged):
        expanded[max(0, frame - 1):min(len(fd), frame + 3)] = True

    valid = ~expanded
    valid[0] = False  # Conservatively omit undefined-FD boundary.

    np.savez_compressed(
        PROCESSED / f"{subject}_model_inputs.npz",
        Y=Y,
        C=C,
        valid_motion=valid,
        frame=np.arange(len(Y)),
        roi_names=np.array(ROIS),
        confound_names=np.array(columns),
    )
    summary.append({
        "subject": subject,
        "frames": len(Y),
        "n_rois": Y.shape[1],
        "n_confounds": C.shape[1],
        "motion_valid_frames": int(valid.sum()),
        "max_motion_flagged_percent": 100 * expanded.mean(),
        "retain_by_motion_rule": bool(expanded.mean() <= 0.20),
    })

result = pd.DataFrame(summary)
result.to_csv(OUT / "model_input_summary.csv", index=False)
print(result.to_string(index=False))
print("\nSaved 21 model-input files.")
print("No nuisance regression or standardization has been fitted yet.")