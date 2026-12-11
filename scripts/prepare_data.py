"""Retrieve the pinned public dataset and only the required Tunnel derivatives."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def command(args, cwd=None):
    print("+", " ".join(map(str, args)), flush=True)
    subprocess.run(list(map(str, args)), cwd=cwd, check=True)


def git_head(folder):
    return subprocess.check_output(
        ["git", "-C", str(folder), "rev-parse", "HEAD"], text=True
    ).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--metadata-only", action="store_true",
        help="Install catalogs, confounds, and alignments; skip BOLD/audio files.",
    )
    args = parser.parse_args()
    for tool in ["git", "datalad", "git-annex"]:
        if not shutil.which(tool):
            raise RuntimeError(f"{tool} is required; see docs/REPRODUCING.md.")
    pins = json.loads((ROOT / "config/checkpoints.json").read_text())
    repo = ROOT / "preprocessing/narratives_catalog"
    repo.parent.mkdir(parents=True, exist_ok=True)
    if not (repo / ".git").exists():
        command(["datalad", "install", "-s", "///labs/hasson/narratives", repo])
    if git_head(repo) != pins["dataset_commit"]:
        command(["git", "checkout", pins["dataset_commit"]], cwd=repo)
    command(["datalad", "get", "-n", "stimuli", "derivatives/fmriprep"], cwd=repo)
    command(["datalad", "get", "-n", "gentle", "transcripts"], cwd=repo / "stimuli")
    for relative, key in [
        ("stimuli", "stimuli_commit"),
        ("stimuli/gentle", "gentle_commit"),
        ("derivatives/fmriprep", "fmriprep_commit"),
    ]:
        if git_head(repo / relative) != pins[key]:
            raise RuntimeError(f"{relative}: installed subdataset differs from pin.")
    command([
        "datalad", "get", "stimuli/gentle/tunnel/align.csv",
        "stimuli/gentle/tunnel/align.json",
        "stimuli/transcripts/tunnel_transcript.txt",
    ], cwd=repo)
    files = []
    for subject in pins["subjects"]:
        stem = f"sub-{subject}/func/sub-{subject}_task-tunnel"
        files.extend([
            f"derivatives/fmriprep/{stem}_desc-confounds_regressors.tsv",
            f"derivatives/fmriprep/{stem}_desc-confounds_regressors.json",
        ])
        if not args.metadata_only:
            prefix = f"derivatives/fmriprep/{stem}_space-MNI152NLin6Asym_res-native"
            files.extend(prefix + suffix for suffix in [
                "_desc-preproc_bold.nii.gz", "_desc-preproc_bold.json",
                "_desc-brain_mask.nii.gz", "_desc-brain_mask.json",
            ])
    if not args.metadata_only:
        files.append("stimuli/tunnel_audio.wav")
    command(["datalad", "get", *files], cwd=repo)
    if not args.metadata_only:
        audio = ROOT / "preprocessing/data/raw/stimuli/tunnel_audio.wav"
        audio.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(repo / "stimuli/tunnel_audio.wav", audio)
    print("Requested dataset content is ready.")


if __name__ == "__main__":
    main()
