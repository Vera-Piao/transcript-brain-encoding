"""Check a source-only checkout without importing GPU extraction scripts."""
import ast
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    scripts = sorted(
        p for p in ROOT.rglob("*.py")
        if not any(part.startswith(".") for part in p.relative_to(ROOT).parts)
    )
    for p in scripts:
        ast.parse(p.read_text(), filename=str(p.relative_to(ROOT)))
    print(f"Source syntax: {len(scripts)} Python files parsed.")
    print("Active Python:", sys.version.split()[0])
    for package in [
        "numpy", "pandas", "scipy", "scikit-learn", "matplotlib",
        "joblib", "threadpoolctl",
    ]:
        try:
            print(f"{package}: {version(package)}")
        except PackageNotFoundError as e:
            raise RuntimeError("Install requirements.txt in the active environment.") from e
    manifest = json.loads((ROOT / "config/bundled_results.json").read_text())
    for relative, expected in manifest.items():
        p = ROOT / relative
        if not p.is_file():
            raise FileNotFoundError(f"Missing bundled input: {relative}")
        if hashlib.sha256(p.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Bundled input has changed: {relative}")
    print(f"Bundled assets: {len(manifest)} hashes verified.")
    splits = sorted((ROOT / "reference/splits").glob("*.npz"))
    assert len(splits) == 105
    for p in splits:
        with np.load(p) as split:
            assert int(split["n_inner"]) == 3
            assert not np.intersect1d(split["train"], split["test"]).size
            for k in range(3):
                assert not np.intersect1d(
                    split[f"inner_train_{k}"], split[f"inner_validation_{k}"]
                ).size
    scores = pd.read_csv(ROOT / "final_analysis/outputs/pathways/participant_seed_means.csv")
    assert len(scores) == 6048 and scores.subject.nunique() == 21
    assert set(scores.pathway) == {"embedding_only", "lexical_only", "joint"}
    assert set(scores.rate) == {.05, .15, .30, .50, .75, 1.0}
    np.testing.assert_allclose(
        scores.paired_loss, scores.reference_r2 - scores.perturbed_r2, atol=1e-12
    )
    np.testing.assert_allclose(
        scores.change_in_gain, scores.perturbed_gain - scores.clean_gain, atol=1e-12
    )
    print("105 splits and 6,048 participant/pathway means checked.")
    print("Source-only checks passed; no model was fitted or downloaded.")


if __name__ == "__main__":
    main()
