from pathlib import Path
import json

import nibabel as nib
import numpy as np
import pandas as pd
from nilearn import datasets

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "narratives_catalog/derivatives/fmriprep"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

manifest = OUT / "bold_download_manifest.txt"
files = manifest.read_text().splitlines()

rows = []
for name in files:
    if not name.endswith("_desc-preproc_bold.nii.gz"):
        continue

    path = DATA / name
    mask_path = path.with_name(
        path.name.replace(
            "_desc-preproc_bold.nii.gz",
            "_desc-brain_mask.nii.gz",
        )
    )
    json_path = path.with_name(
        path.name.removesuffix(".nii.gz") + ".json"
    )

    if not all(p.is_file() for p in [path, mask_path, json_path]):
        raise FileNotFoundError(f"Missing content for {path.name}")

    bold = nib.load(path)
    mask = nib.load(mask_path)

    assert len(bold.shape) == 4, path.name
    assert bold.shape[:3] == mask.shape, path.name
    assert np.allclose(bold.affine, mask.affine), path.name

    metadata = json.loads(json_path.read_text())
    rows.append({
        "subject": path.name.split("_")[0],
        "shape": str(bold.shape),
        "voxel_sizes": str(bold.header.get_zooms()[:3]),
        "orientation": "".join(nib.aff2axcodes(bold.affine)),
        "header_time_unit": bold.header.get_xyzt_units()[1],
        "header_tr": float(bold.header.get_zooms()[3]),
        "json_tr": metadata.get("RepetitionTime"),
        "mask_matches_bold": True,
    })

summary = pd.DataFrame(rows)
summary.to_csv(OUT / "preprocessed_image_check.csv", index=False)

print("\n=== Preprocessed BOLD and mask checks ===")
print(summary.to_string(index=False))
assert len(summary) == 21

# Download once into this project so its location is explicit.
print("\n=== Fetching Harvard–Oxford atlas ===", flush=True)
atlas = datasets.fetch_atlas_harvard_oxford(
    "cort-maxprob-thr25-2mm",
    data_dir=str(ROOT / "atlas_cache"),
    symmetric_split=True,
)

maps = atlas.maps
atlas_img = nib.load(maps) if isinstance(maps, (str, Path)) else maps

destination = ROOT / "atlas_cache/harvard_oxford_cortical_split.nii.gz"
nib.save(atlas_img, destination)

labels = pd.DataFrame({
    "index": range(len(atlas.labels)),
    "name": list(atlas.labels),
})
labels.to_csv(OUT / "atlas_labels.csv", index=False)

print("\n=== Candidate ROI labels ===")
selected = labels["name"].str.contains(
    "middle temporal|angular|heschl",
    case=False,
    regex=True,
)
print(labels.loc[selected].to_string(index=False))
print("\nAtlas image:", destination)
print("Atlas shape:", atlas_img.shape)
print("Atlas orientation:", nib.aff2axcodes(atlas_img.affine))
print("\nSaved image checks and atlas labels.")