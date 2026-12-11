"""Command-line entry point for lightweight reconstruction and full experiments."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent

STAGES = {
    "preprocess": [
        "preprocessing/download_model_bold.py",
        "preprocessing/prepare_roi_inputs.py",
        "preprocessing/extract_roi_signals.py",
        "preprocessing/prepare_model_arrays.py",
        "preprocessing/build_acoustic_features.py",
        "preprocessing/build_lexical_features.py",
        "preprocessing/build_glove_features.py",
        "preprocessing/build_gpt2_features.py",
    ],
    "reference": ["reference/make_final_splits.py", "reference/train_final_reference.py"],
    "qwen": [
        "qwen/check_qwen_environment.py",
        "qwen/check_qwen_single_windows.py",
        "qwen/prepare_qwen_alignment.py",
        "qwen/build_qwen_reference.py",
        "qwen/train_qwen_reference.py",
        "qwen/compare_qwen_reference.py",
    ],
    "formal": [
        "reference/prepare_replacement_candidates.py",
        "reference/make_formal_corruptions.py",
        "reference/build_formal_embeddings.py --all",
        "reference/evaluate_formal.py",
        "reference/summarize_uncertainty.py",
        "reference/plot_formal_results.py",
    ],
    "context": [
        "reference/make_formal_corruptions.py --context-only",
        "reference/build_formal_embeddings.py --all --context-only",
        "reference/evaluate_formal.py --context-only",
        "reference/final_inference.py",
    ],
    "high-error": [
        "high_error/make_high_corruptions.py",
        "high_error/build_high_embeddings.py --all",
        "high_error/evaluate_high_rates.py",
        "high_error/verify_high_rates.py",
        "high_error/plot_high_rates.py",
    ],
    "stress": [
        "stress_tests/run_embedding_stress.py",
        "stress_tests/make_stress_figure.py",
    ],
    "final": [
        "final_analysis/train_separate.py",
        "final_analysis/build_noisy_lexical.py",
        "final_analysis/evaluate_pathways.py",
        "final_analysis/analyze_rqs.py",
        "final_analysis/verify_results.py",
        "final_analysis/plot_results.py",
    ],
}


def execute(relative, extra=(), dry_run=False):
    """Use the active interpreter and stop immediately if a stage fails."""
    import shlex
    parts = shlex.split(relative)
    command = [sys.executable, str(ROOT / parts[0]), *parts[1:], *extra]
    print("+", shlex.join(command), flush=True)
    if not dry_run:
        subprocess.run(command, cwd=ROOT, check=True)


def workspace():
    for folder in [
        "preprocessing/outputs", "preprocessing/data/processed",
        "preprocessing/data/raw/stimuli", "qwen/outputs", "qwen/data/processed",
        "reference/outputs", "reference/splits", "high_error/outputs/evaluation",
        "stress_tests/outputs", "final_analysis/outputs",
    ]:
        (ROOT / folder).mkdir(parents=True, exist_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, help_text in [
        ("check", "Check source syntax, dependencies, assets, and result-table integrity."),
        ("results", "Recompute all 92 final contrasts from included numerical tables."),
        ("figures", "Plot the final reference, dose/pathway, and method comparisons."),
        ("test", "Run mathematical and leakage-regression tests."),
        ("original-stats", "Recompute the original 190 contrasts from included tables."),
    ]:
        sub.add_parser(name, help=help_text)
    data = sub.add_parser("data", help="Fetch the pinned public dataset.")
    data.add_argument("--metadata-only", action="store_true")
    checkpoints = sub.add_parser("checkpoints", help="Download selected pinned resources.")
    for name in ["gpt2", "qwen", "glove"]:
        checkpoints.add_argument("--" + name, action="store_true")
    stage = sub.add_parser("stage", help="Execute one expensive experimental stage.")
    stage.add_argument("name", choices=STAGES)
    stage.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    workspace()
    if args.command == "check":
        execute("scripts/check_submission.py")
    elif args.command == "results":
        execute("final_analysis/analyze_rqs.py")
        execute("scripts/verify_statistics.py")
    elif args.command == "figures":
        execute("final_analysis/plot_results.py")
    elif args.command == "original-stats":
        execute("reference/final_inference.py")
        execute("scripts/verify_statistics.py", ["--original"])
    elif args.command == "test":
        subprocess.run(
            [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
            cwd=ROOT, check=True,
        )
    elif args.command == "data":
        execute("scripts/prepare_data.py", ["--metadata-only"] if args.metadata_only else [])
    elif args.command == "checkpoints":
        selected = ["--" + n for n in ["gpt2", "qwen", "glove"] if getattr(args, n)]
        if not selected:
            parser.error("Select at least one checkpoint.")
        execute("scripts/download_checkpoints.py", selected)
    elif args.command == "stage":
        for command in STAGES[args.name]:
            execute(command, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
