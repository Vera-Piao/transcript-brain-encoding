# Reproducing the analysis

## 1. Two levels of reproduction

**Score-table reconstruction** uses the bundled participant scores. It recomputes
the 92 final paired contrasts, the original 190 contrasts, uncertainty, and
multiple-testing decisions. This is a functional, CPU-only entry point for
reviewing the reported statistics.

**A full experiment** starts with public audio/BOLD, extracts features, trains
reference encoders, and evaluates corruptions. It requires external resources
and the original MPS extraction policy. The compact score tables are not presented
as a substitute for re-executing neural prediction.

## 2. Environment

The recorded environment used Python 3.13.2 on macOS/Apple M5 with 24 GiB memory.
The lightweight route requires only `requirements.txt`. To reproduce feature
extraction and fitting:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-full.txt
python -m pip install https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl
python -m pip check
```

Install Git and git-annex using the operating system's package manager.
For the tested macOS workflow, git-annex can be installed with Homebrew:

```bash
brew install git-annex
git --version
git annex version
datalad --version
```

The DataLad Python package is in `requirements-full.txt`. MPS availability is
checked by `qwen/check_qwen_environment.py`. Heavy GPT-2 perturbation extraction
and Qwen extraction retain the recorded MPS policy and stop if it is unavailable.
Do not silently treat a different device/precision as numerically identical.

## 3. Public data and pretrained resources

`config/checkpoints.json` pins:

- Narratives dataset commit `6c066679613024cb53906252d5c35d14b9fc8cbd`
  and the installed stimuli, Gentle, and fMRIPrep subdatasets.
- GPT-2 revision `607a30d783dfa663caf39e06633721c8d4cfcd7e`.
- Qwen3-1.7B-Base revision `ea980cb0a6c2ae4b936e82123acc929f1cec04c1`.
- The SHA-256 digest of GloVe 6B 300d.
- The exact 21 participant identifiers.

Download the data and selected checkpoints explicitly:

```bash
python run.py data
python run.py checkpoints --gpt2 --qwen --glove
```

The first command installs the DataLad catalogs and retrieves the Tunnel alignment,
audio, confounds, and required MNI152NLin6Asym preprocessed BOLD/masks. A
`--metadata-only` option skips BOLD/audio retrieval.
The second command downloads several GB. GloVe extraction selects only the 300d
member and checks its digest. These files are ignored by Git.

## 4. Full stage order

Run the stages from the repository root. Each stage stops at its first error.

```bash
python run.py stage preprocess
python run.py stage reference
python run.py stage qwen
python run.py stage formal
python run.py stage context
python run.py stage high-error
python run.py stage stress
python run.py stage final
```

The main and protected-target stages must both finish before the original
190-contrast analysis, which is run at the end of `context`. The Qwen reference
comparison must finish before final analysis, because the 92-contrast family
includes Qwen original-transcript gains.

| Stage | Output |
|---|---|
| `preprocess` | Four ROI signals; motion masks/confounds; acoustic, lexical, GloVe and GPT-2 arrays |
| `reference` | 105 exact temporal splits; A/AL/G/T reference fits and held-out predictions |
| `qwen` | Single-window repeatability check; fixed-layer Qwen features; 105 Qwen reference fits |
| `formal` | Replacement pools; 20 random/content conditions; whole-transcript frozen evaluation |
| `context` | 20 protected-target conditions; context evaluation; original 190 contrasts |
| `high-error` | 20 additional high-rate conditions; six-rate evaluation and operational threshold check |
| `stress` | Three-model ablation and 50-permutation diagnostics |
| `final` | 315 independently regularized outer fits; 30-text three-pathway evaluation; final 92 contrasts |

Use `python run.py stage NAME --dry-run` to inspect every command first.
The existing lower-rate transcripts and replacements are retained when constructing
the high-rate manifests. Completed extraction/fitting stages have the original
resume checks; they do not silently reuse an incompatible configuration.

## 5. Model and statistic conventions

- 49 nuisance columns; 36 delayed acoustic columns; 16 delayed lexical columns;
  128 embedding columns after training-only PCA and four delays.
- GloVe 300d; GPT-2 state 8, 768d; Qwen state 19, 2048d. Contextual states use
  the final subword with at most 32 causal tokens.
- Qwen uses FP16, batch one, no padding. GPT-2 uses the recorded FP32 policy.
- Five outer calendar blocks, three inner calendar windows, 30-second buffers,
  and contextual/delay support exclusions. PCA/scaling use training data only.
- Shared penalties distinguish nuisance from all stimulus features. Separate
  penalties distinguish nuisance, AL controls, and embeddings. The latter has
  392 candidates including exact embedding exclusion.
- Positive loss means worse prediction. R2 is pooled against training-fold means.
- Average seeds within participants, then bootstrap 21 participants.
- Final inference: 99,999 sign flips (seed 20261218), 20,000 bootstrap samples
  (seed 20261219), Holm over 92 fixed exploratory contrasts.

Historical families are separate: 190 original comparisons, 12 initial Qwen
comparisons, 24 diagnostics (also checked with the preceding 202), and 96
high-rate comparisons. These are not claimed as one prospectively fixed family.

## 6. Included and regenerated assets

Included score tables preserve participant-level estimates and pathway means,
not individual raw scans. Their SHA-256 hashes are in
`config/bundled_results.json`. The exact split arrays are included so a reviewer
can inspect censoring and temporal separation without downloading the dataset.

The full run generates raw/processed data, pretrained caches, fitted models,
corruption manifests and embeddings, and prediction archives. They are excluded
from the source submission because they dominate disk use and can be rebuilt.
The original recording/transcript attribution is in `THIRD_PARTY.md`.

## 7. Validation scope

`python run.py check` is a packaging and numerical-table check.
`python run.py test` validates the ridge solver, exclusion behavior, and
training-only preprocessing on deterministic synthetic problems.
`python run.py results` and `original-stats` numerically compare reconstructed
inference with the retained experiment outputs.

The original experiments were executed before packaging. Packaging validation
does not imply that every large public download and GPU stage has been rerun
from scratch in a new environment.
