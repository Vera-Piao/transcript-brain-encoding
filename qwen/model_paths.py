"""Resolve the pinned checkpoint after cloning or moving the repository."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def checkpoint_record():
    """Check the experiment pin and prefer this clone's relative model cache."""
    metadata = ROOT / "outputs/qwen_checkpoint.json"
    if not metadata.is_file():
        raise FileNotFoundError("Run python run.py checkpoints --qwen first.")
    record = json.loads(metadata.read_text())
    pin = json.loads((ROOT.parent / "config/checkpoints.json").read_text())["qwen"]
    if (record["model"], record["revision"]) != (pin["model"], pin["revision"]):
        raise ValueError("Qwen checkpoint does not match the recorded experiment.")
    local = (
        ROOT / "models/huggingface"
        / "models--Qwen--Qwen3-1.7B-Base/snapshots" / pin["revision"]
    )
    if not local.is_dir():
        raise FileNotFoundError(
            f"Checkpoint missing at {local}. Run python run.py checkpoints --qwen."
        )
    return {**record, "local_snapshot": str(local.resolve())}
