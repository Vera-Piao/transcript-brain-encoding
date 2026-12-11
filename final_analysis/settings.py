"""Experiment locations and ROI order; importing this does not load model data."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
M3 = PROJECT / "reference"
Q = PROJECT / "qwen"
OUT = ROOT / "outputs"
OUT.mkdir(parents=True, exist_ok=True)
ROIS = ["left_pMTG", "left_AG", "left_Heschl", "right_Heschl"]
