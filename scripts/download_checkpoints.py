"""Download only explicitly selected, pinned pretrained resources."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpt2", action="store_true")
    parser.add_argument("--qwen", action="store_true")
    parser.add_argument("--glove", action="store_true")
    args = parser.parse_args()
    if not any(vars(args).values()):
        parser.error("Choose --gpt2, --qwen, --glove, or a combination.")
    pins = json.loads((ROOT / "config/checkpoints.json").read_text())
    if args.gpt2 or args.qwen:
        from huggingface_hub import snapshot_download
    for selected, key, cache in [
        (args.gpt2, "gpt2", ROOT / "preprocessing/models/gpt2"),
        (args.qwen, "qwen", ROOT / "qwen/models/huggingface"),
    ]:
        if not selected:
            continue
        pin = pins[key]
        path = snapshot_download(
            repo_id=pin["model"], revision=pin["revision"], cache_dir=str(cache),
            allow_patterns=[
                "*.json", "*.safetensors", "*.model", "merges.txt",
                "vocab.txt", "vocab.json", "*.tiktoken",
            ],
        )
        print(f"{key}: {pin['revision']} downloaded to {path}")
        if key == "qwen":
            output = ROOT / "qwen/outputs/qwen_checkpoint.json"
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(
                {**pin, "local_snapshot": str(Path(path).resolve())}, indent=2
            ) + "\n")
    if args.glove:
        folder = ROOT / "preprocessing/models/glove"
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / "glove.6B.300d.txt"
        if not target.is_file():
            archive = folder / "glove.6B.zip"
            if not archive.is_file():
                temporary = archive.with_suffix(".zip.part")
                with urllib.request.urlopen(
                    "https://nlp.stanford.edu/data/glove.6B.zip"
                ) as source, temporary.open("wb") as dest:
                    shutil.copyfileobj(source, dest, length=1024 * 1024)
                temporary.replace(archive)
            with zipfile.ZipFile(archive) as z:
                with z.open(target.name) as source, target.open("wb") as dest:
                    shutil.copyfileobj(source, dest)
        digest = hashlib.sha256()
        with target.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != pins["glove_sha256"]:
            raise ValueError("GloVe checksum differs from the experiment.")
        print("GloVe 6B 300d checksum verified.")


if __name__ == "__main__":
    main()
