"""Compare recomputed estimates, uncertainty, and tests with recorded outputs."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", action="store_true")
    args = parser.parse_args()
    if args.original:
        archived = ROOT / "expected/original_inference.csv"
        rebuilt = ROOT / "reference/outputs/final_inference/all_contrasts.csv"
    else:
        archived = ROOT / "expected/rq_inference.csv"
        rebuilt = ROOT / "final_analysis/outputs/rq_inference.csv"
    expected = pd.read_csv(archived).set_index("contrast_id").sort_index()
    actual = pd.read_csv(rebuilt).set_index("contrast_id").sort_index()
    pd.testing.assert_index_equal(expected.index, actual.index)
    pd.testing.assert_index_equal(expected.columns, actual.columns)
    worst = 0.0
    for column in expected:
        if (pd.api.types.is_numeric_dtype(expected[column])
                and not pd.api.types.is_bool_dtype(expected[column])):
            a, b = actual[column].to_numpy(), expected[column].to_numpy()
            if not np.allclose(a, b, rtol=1e-10, atol=1e-12, equal_nan=True):
                raise AssertionError(f"Recomputed column differs: {column}")
            valid = np.isfinite(a) & np.isfinite(b)
            if valid.any():
                worst = max(worst, float(np.max(np.abs(a[valid] - b[valid]))))
        else:
            pd.testing.assert_series_equal(actual[column], expected[column])
    print(f"Verified {len(actual)} contrasts; largest numerical difference: {worst:.3g}")
    print("This reconstructs statistics from recorded participant scores, not new neural predictions.")


if __name__ == "__main__":
    main()
