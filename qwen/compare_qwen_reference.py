"""Compare completed Qwen reference scores without retraining any model."""
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
ROOT = Path(__file__).resolve().parent
M3 = ROOT.parent / "reference"
OUT = ROOT / "outputs/reference"
MODELS = ROOT / "models/reference"

def compare_reference():
    old = pd.read_csv(M3 / 'outputs/reference/scores.csv')
    new = pd.read_csv(OUT / 'scores.csv')
    assert len(new) == 84 and set(new.model) == {'Q'}
    assert len(list((MODELS / 'Q').glob('sub-*_fold-*.joblib'))) == 105
    all_scores = pd.concat([old, new], ignore_index=True)
    assert not all_scores.duplicated(['subject', 'roi', 'model']).any()
    assert (all_scores.groupby(['subject', 'roi']).n_test.nunique() == 1).all()
    qpred = pd.read_csv(OUT / 'predictions_Q.csv').sort_values(['subject', 'fold', 'frame']).reset_index(drop=True)
    assert not qpred.duplicated(['subject', 'fold', 'frame']).any()
    for name in ['A', 'AL', 'G', 'T']:
        pred = pd.read_csv(M3 / f'outputs/reference/predictions_{name}.csv').sort_values(['subject', 'fold', 'frame']).reset_index(drop=True)
        assert qpred[['subject', 'fold', 'frame']].equals(pred[['subject', 'fold', 'frame']])
        actual_columns = [c for c in qpred if c.endswith('_actual')]
        assert np.allclose(qpred[actual_columns], pred[actual_columns], rtol=1e-07, atol=1e-07)
    nuisance = all_scores.pivot(index=['subject', 'roi'], columns='model', values='r2_nuisance')
    assert np.allclose(nuisance['Q'], nuisance['AL'], rtol=1e-06, atol=1e-07)
    paired = all_scores.pivot(index=['subject', 'roi'], columns='model', values='r2').reset_index()
    contrasts = []
    for other in ['AL', 'G', 'T']:
        name = f'Q_minus_{other}'
        paired[name] = paired['Q'] - paired[other]
        contrasts.append(name)
    paired.to_csv(OUT / 'paired_comparisons.csv', index=False)
    all_scores.to_csv(OUT / 'all_reference_scores.csv', index=False)
    print('\nAll five models use identical test frames and actual BOLD values.')
    print('Nuisance baseline scores reproduce the existing baseline.')
    print('\n=== Median reference R2 ===')
    print(paired.groupby('roi')[['A', 'AL', 'G', 'T', 'Q']].median().round(5).to_string())
    print('\n=== Median participant-paired Qwen gains ===')
    print(paired.groupby('roi')[contrasts].median().round(6).to_string())
    print('\n=== Positive paired gains: participants out of 21 ===')
    print(paired.groupby('roi')[contrasts].agg(lambda x: int((x > 0).sum())).to_string())
    parameters = pd.read_csv(OUT / 'parameters.csv')
    print('\n=== Selected Qwen stimulus penalties ===')
    print(parameters.stimulus_penalty.value_counts().sort_index().to_string())
    print('\nReference comparison complete. No corruption experiments or new layer search performed.')

def uncertainty():
    paired = pd.read_csv(OUT / "paired_comparisons.csv")
    subjects = sorted(paired.subject.unique())
    assert len(subjects) == 21
    vectors, labels = [], []
    for roi, group in paired.groupby("roi"):
        group = group.set_index("subject").reindex(subjects)
        for contrast in ["Q_minus_AL", "Q_minus_G", "Q_minus_T"]:
            x = group[contrast].to_numpy()
            assert len(x) == 21 and np.isfinite(x).all()
            vectors.append(x)
            labels.append(dict(roi=roi,contrast=contrast))
    X = np.column_stack(vectors)
    assert X.shape == (21,12)
    rng = np.random.default_rng(20261211)
    sampled = rng.integers(0,21,size=(20000,21))
    boot = X[sampled].mean(axis=1)
    observed = X.mean(axis=0)
    count = np.zeros(12,dtype=int)
    rng = np.random.default_rng(20261212)
    n = 99999
    for begin in range(0,n,5000):
        signs = rng.choice([-1.,1.],size=(min(5000,n-begin),21))
        count += (np.abs(signs @ X / 21) >= np.abs(observed)[None]-1e-15).sum(axis=0)
    p = (count+1)/(n+1)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1,np.maximum.accumulate((12-np.arange(12))*p[order]))
    result = pd.DataFrame(labels)
    result["mean_gain"] = observed
    result["median_gain"] = np.median(X,axis=0)
    result["mean_ci_low"] = np.quantile(boot,.025,axis=0)
    result["mean_ci_high"] = np.quantile(boot,.975,axis=0)
    result["positive_count"] = (X>0).sum(axis=0)
    result["p_signflip"] = p
    result["p_holm_12"] = adjusted
    result.to_csv(OUT / "qwen_paired_inference.csv",index=False)
    (OUT / "qwen_inference_notes.txt").write_text(
        "Post-presentation exploratory extension: 12 new contrasts across four ROIs and three comparators.\n"
        "Separate global Holm family for these 12 Qwen comparisons, not the previous 190 tests.\n"
        "20,000 participant bootstrap resamples, seed 20261211. Pointwise 95% mean-gain intervals, not simultaneous.\n"
        "99,999 two-sided paired sign flips, seed 20261212. Assumes symmetric differences under the zero-mean null.\n"
        "Conditional on this story and existing outer splits. Previously viewed results mean this is not an independent confirmatory replication.\n"
        "Qwen fixed layer 19, 32 model tokens, FP16 single-window extraction. Tokenizer context and numerical precision differ from GPT-2.\n")
    print("\n=== Paired gains and uncertainty (12-comparison Holm family) ===")
    print(result.round(6).to_string(index=False))
    print("\nNo training, feature extraction, or layer selection performed.")

if __name__ == "__main__":
    with threadpool_limits(limits=1):
        compare_reference()
        uncertainty()
