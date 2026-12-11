from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent
REPO = ROOT / "narratives_catalog/derivatives/fmriprep"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

subjects = [
    "001", "005", "022", "025", "026", "041", "052",
    "053", "055", "056", "057", "058", "059", "060",
    "061", "062", "063", "064", "065", "066", "069",
]

available = set(subprocess.check_output(
    ["git", "-C", str(REPO),
     "ls-tree", "-r", "--name-only", "HEAD"],
    text=True,
).splitlines())

selected = []
for number in subjects:
    stem = (
        f"sub-{number}/func/sub-{number}_task-tunnel"
        "_space-MNI152NLin6Asym_res-native"
    )
    for suffix in [
        "_desc-preproc_bold.nii.gz",
        "_desc-preproc_bold.json",
        "_desc-brain_mask.nii.gz",
        "_desc-brain_mask.json",
    ]:
        name = stem + suffix
        if name not in available:
            raise FileNotFoundError(name)
        selected.append(name)

manifest = OUT / "bold_download_manifest.txt"
manifest.write_text("\n".join(selected) + "\n")
print(f"Verified {len(selected)} files for 21 participants.", flush=True)
print(f"Manifest saved to {manifest}", flush=True)

# Sequential retrieval limits simultaneous large downloads.
# DataLad skips content already available locally.
for index, name in enumerate(selected, start=1):
    print(f"\n[{index}/{len(selected)}] {name}", flush=True)
    subprocess.run(
        ["datalad", "get", name],
        cwd=REPO,
        check=True,
    )

print("\nAll requested BOLD images and masks retrieved.")