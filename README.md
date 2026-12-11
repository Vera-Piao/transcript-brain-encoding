# Transcript sensitivity in language–brain encoding

**Author:** Vera Piao · STATS 402 final project  
**Domain:** Data science + cognitive neuroscience

This repository implements a controlled fMRI encoding audit. It compares GloVe,
GPT-2, and Qwen3-1.7B-Base beyond nuisance, acoustic, and lexical controls, and
evaluates transcript substitutions through separate feature pathways and
regularization schemes.

The experiments use 21 participants listening to the *Tunnel* story from the
public Narratives dataset, four anatomical ROIs, five outer temporal folds,
three inner validation blocks, and training-only PCA/scaling.

## Quick start: reconstruct the reported statistics

This mode runs on CPU from the compact recorded numerical tables included here.
It **does not download neuroimaging data or pretrained models**.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py check
python run.py test
python run.py results
python run.py figures
```

- `check` validates source syntax, bundled-file checksums, split indices, and
  participant/pathway table identities.
- `test` checks the block ridge solver against direct solves, exact embedding
  exclusion, and the separation of training and held-out preprocessing.
- `results` recomputes all 92 final contrasts, sign-flip tests, bootstrap
  intervals, and Holm correction, then checks every output column against
  `expected/rq_inference.csv`.
- `figures` writes reference-gain, dose/pathway, and method-comparison plots
  into `final_analysis/outputs/figures/`.

For the earlier whole-transcript and protected-target analysis:

```bash
python run.py original-stats
```

This reconstructs and checks its 190 contrasts. Statistical reconstruction from
scores is distinct from rerunning neural predictions.

## Full experiment from public data

The full implementation is included. It requires additional downloads and the
recorded Apple MPS extraction configuration. Follow
[docs/REPRODUCING.md](docs/REPRODUCING.md) for system dependencies, resource pins,
installation, stage order, and commands.

```text
public data + frozen checkpoints
    -> preprocessing and ROI extraction
    -> shared-penalty reference encoders and Qwen extension
    -> main and protected-target substitutions
    -> high-rate and embedding stress experiments
    -> separate-penalty encoders and matched-pathway evaluation
    -> paired statistics, checks, and figures
```

Review a stage without executing it:

```bash
python run.py stage final --dry-run
```

## Repository map

| Directory | Purpose |
|---|---|
| `preprocessing/` | BOLD retrieval, atlas/ROI extraction, motion/confound arrays, acoustic/lexical features, frozen GloVe/GPT-2 features |
| `reference/` | Temporal splits, shared-penalty fits, matched replacements, main/context interventions and original analysis |
| `qwen/` | Hardware/repeatability checks, pinned extraction, reference training and comparison |
| `high_error/` | Nested 30%, 50%, 75%, and maximum feasible substitutions |
| `stress_tests/` | Frozen embedding ablation and temporal permutation |
| `final_analysis/` | Separate penalties and final three-pathway RQs |
| `scripts/` | Dataset/checkpoint setup and submission/result verification |
| `tests/` | Solver and training-only preprocessing checks |
| `config/` | Dataset/model pins, source provenance, and bundled-asset hashes |
| `expected/` | Recorded inference tables for numerical reconstruction checks |
| `docs/` | Full reproduction instructions and attribution |

The score tables and 105 exact split files are deliberate, small reproducibility
assets. Raw BOLD, audio, model weights, environments, intermediate embeddings,
fitted models, large predictions, and debug logs are excluded. The full workflow
downloads or regenerates them.

## Research questions and settings

1. **Incremental utility:** do language features improve held-out prediction over
   nuisance + acoustic + lexical controls?
2. **Error pathways:** how do substitutions affect accuracy and incremental
   embedding value when entering embeddings, lexical statistics, or both?
3. **Regularization:** how do shared versus separate stimulus penalties change
   these estimates?

Random substitutions use six nominal rates and five seeds. The maximum replaces
all 2,912 eligible positions, about 88% of 3,309 timed words. Lexical corruption
updates length and frequency; word/phoneme counts and timestamps stay fixed.
The original lower-rate study also evaluates content targeting and 300 protected
correct targets. Qwen has reference, ablation, and permutation analyses, but
**no transcript-substitution experiment**.

Every full model includes the same controls. `G`, `T`, and `Q` mean `AL + GloVe`,
`AL + GPT-2`, and `AL + Qwen`. Positive loss means
`R2(reference) - R2(perturbed)`. Predictive R2 uses pooled deviations from
training-fold means, not the test-set mean. Paired gains must not be inferred
by subtracting model-wise median scores.

No final integrated contrast passes its 92-test Holm correction. The analysis
characterizes sensitivity and predictive utility under these settings; it does
not establish equivalence, general robustness, or a universal failure threshold.

## Implementation and provenance

The submission preserves the executed numerical algorithms. Packaging changes
rename stage directories, resolve checkpoint paths relative to the clone, pin
GPT-2 to the recorded revision, and separate statistical analysis from feature
loading. `config/source_provenance.json` records original and submitted source
hashes. Design files retain the exploratory chronology.

The Schur-complement solver searches independent nuisance, acoustic/lexical, and
embedding penalties. Its 392 candidates include exact embedding exclusion.
PCA, scaling, and selection use training/inner-validation splits. Corrupted inputs
are evaluated with frozen transforms and coefficients.

## Known issues and scope

- One story and four anatomical ROI averages; analyses are exploratory.
- The 92 final tests and historical correction families are documented separately.
- Extraction was recorded on Apple M5 with 24 GiB memory. Exact MPS numerical
  behavior is not asserted for CUDA or CPU.
- Qwen padded batches failed a historical numerical comparison. The accepted
  policy is unpadded batch size one. The optional
  `qwen/download_and_check_qwen.py` retains that diagnostic and can fail; it is
  not part of the normal stage runner.
- A full rerun depends on public resources and requires substantial disk space
  and time. Quick-start commands perform no large downloads.
- Fitted `joblib` models are generated locally; none are shipped.
- The report, statement, and presentation are separate deliverables.

## Attribution

See [docs/THIRD_PARTY.md](docs/THIRD_PARTY.md) for papers and external resources.
OpenAI Codex assisted with implementation, debugging, and repository
documentation. Numerical outputs derive from recorded experiments; the author
is responsible for reviewing the submitted code.
