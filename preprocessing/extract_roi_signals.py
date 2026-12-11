from pathlib import Path
import nibabel as nib
from nibabel.processing import resample_from_to
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "narratives_catalog/derivatives/fmriprep"
OUT = ROOT / "outputs"
PROCESSED = ROOT / "data/processed"
PROCESSED.mkdir(parents=True, exist_ok=True)

atlas = nib.load(
    ROOT / "atlas_cache/harvard_oxford_cortical_split.nii.gz"
)
labels = pd.read_csv(OUT / "atlas_labels.csv").set_index("index")

ROIS = {
    23: "left_pMTG",
    41: "left_AG",
    89: "left_Heschl",
    90: "right_Heschl",
}
print("Selected atlas labels:")
for index, name in ROIS.items():
    print(name, ":", labels.loc[index, "name"])

files = [
    DATA / name
    for name in (OUT / "bold_download_manifest.txt").read_text().splitlines()
    if name.endswith("_desc-preproc_bold.nii.gz")
]

coverage_rows = []
fig, axes = plt.subplots(3, 4, figsize=(12, 8))
examples = ["sub-001", "sub-057", "sub-069"]

for number, path in enumerate(files, start=1):
    subject = path.name.split("_")[0]
    print(f"[{number}/{len(files)}] {subject}", flush=True)

    bold = nib.load(path)
    mask_path = path.with_name(
        path.name.replace(
            "_desc-preproc_bold.nii.gz", "_desc-brain_mask.nii.gz"
        )
    )
    mask_img = nib.load(mask_path)
    assert bold.shape[:3] == mask_img.shape
    assert np.allclose(bold.affine, mask_img.affine)

    brain_mask = mask_img.get_fdata() > 0
    atlas_grid = resample_from_to(
        atlas, (bold.shape[:3], bold.affine), order=0
    )
    atlas_data = np.asarray(atlas_grid.dataobj).astype(np.int16)

    data = bold.get_fdata(dtype=np.float32)
    mean_bold = data.mean(axis=3)

    result = pd.DataFrame({
        "frame": np.arange(bold.shape[3]),
        "scan_time_seconds": np.arange(bold.shape[3]) * 1.5,
    })

    for column, (index, roi_name) in enumerate(ROIS.items()):
        anatomical = atlas_data == index
        total = int(anatomical.sum())
        inside = anatomical & brain_mask

        signals = data[inside]
        if len(signals) == 0:
            raise ValueError(f"{subject}: empty ROI {roi_name}")

        finite = np.isfinite(signals).all(axis=1)
        usable = np.zeros(len(signals), dtype=bool)
        usable[finite] = signals[finite].std(axis=1) > 1e-6

        if not usable.any():
            raise ValueError(f"{subject}: no usable voxels in {roi_name}")

        result[roi_name] = signals[usable].mean(
            axis=0, dtype=np.float64
        )

        effective_mask = np.zeros(brain_mask.shape, dtype=np.uint8)
        effective_mask[inside] = usable.astype(np.uint8)
        nib.save(
            nib.Nifti1Image(effective_mask, bold.affine),
            PROCESSED / f"{subject}_{roi_name}_mask.nii.gz",
        )

        coverage_rows.append({
            "subject": subject,
            "roi": roi_name,
            "atlas_voxels_in_bold_grid": total,
            "voxels_in_brain_mask": int(inside.sum()),
            "coverage_fraction": float(inside.sum() / total)
                if total else np.nan,
            "nonfinite_voxels": int((~finite).sum()),
            "usable_voxels": int(usable.sum()),
        })

        if subject in examples:
            row = examples.index(subject)
            ax = axes[row, column]
            z = int(np.median(np.where(effective_mask)[2]))
            values = mean_bold[brain_mask]
            low, high = np.percentile(values, [2, 98])
            ax.imshow(
                mean_bold[:, :, z].T,
                origin="lower", cmap="gray",
                vmin=low, vmax=high,
            )
            ax.contour(
                effective_mask[:, :, z].T,
                levels=[0.5], colors="red", linewidths=0.8,
            )
            ax.set_title(f"{subject}\n{roi_name}, slice {z}", fontsize=9)
            ax.axis("off")

    result.to_csv(
        PROCESSED / f"{subject}_roi_preproc_timeseries.csv",
        index=False,
    )
    pd.DataFrame(coverage_rows).to_csv(
        OUT / "roi_coverage.csv", index=False
    )
    del data, mean_bold, signals

fig.tight_layout()
fig.savefig(OUT / "roi_alignment_check.png", dpi=180)
plt.close(fig)

coverage = pd.DataFrame(coverage_rows)
print("\n=== Coverage summary ===")
print(
    coverage.groupby("roi")[
        ["coverage_fraction", "usable_voxels"]
    ].agg(["min", "median", "max"]).round(3).to_string()
)
print("\n=== ROIs with coverage below 80% (review flags only) ===")
print(
    coverage.loc[
        coverage["coverage_fraction"] < 0.8,
        ["subject", "roi", "coverage_fraction"],
    ].to_string(index=False)
)
print("\nFinished. Saved 21 ROI time-series files.")