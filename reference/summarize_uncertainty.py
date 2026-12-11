"""Participant bootstrap summaries, conditional on this story and five seeds."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs/formal_evaluation'
table = pd.read_csv(OUT / 'participant_seed_means.csv')
assert not table.duplicated(['model', 'subject', 'roi', 'kind', 'rate']).any()
subjects = sorted(table.subject.unique())
assert len(subjects) == 21
rng = np.random.default_rng(20261205)
indices = rng.integers(0, len(subjects), size=(20000, len(subjects)))
rows = []

def summarize(values, family, model, roi, kind='', rate=np.nan):
    values = values.reindex(subjects)
    assert values.notna().all() and len(values) == 21
    x = values.to_numpy(dtype=float)
    means = x[indices].mean(axis=1)
    medians = np.median(x[indices], axis=1)
    rows.append(dict(family=family, model=model, roi=roi, kind=kind, rate=rate,
                     n=21, mean=float(x.mean()), mean_ci_low=float(np.quantile(means, .025)),
                     mean_ci_high=float(np.quantile(means, .975)), median=float(np.median(x)),
                     median_ci_low=float(np.quantile(medians, .025)), median_ci_high=float(np.quantile(medians, .975)),
                     positive_count=int((x > 0).sum())))

for (model, roi, kind, rate), group in table.groupby(['model', 'roi', 'kind', 'rate']):
    summarize(group.set_index('subject').paired_loss, 'loss', model, roi, kind, rate)
for (model, roi, kind), group in table.groupby(['model', 'roi', 'kind']):
    wide = group.pivot(index='subject', columns='rate', values='paired_loss')
    summarize(wide[.15] - wide[.05], 'dose_15_minus_5', model, roi, kind)
for (model, roi, rate), group in table.groupby(['model', 'roi', 'rate']):
    wide = group.pivot(index='subject', columns='kind', values='paired_loss')
    summarize(wide['content'] - wide['random'], 'content_minus_random', model, roi, rate=rate)
for (roi, kind, rate), group in table.groupby(['roi', 'kind', 'rate']):
    wide = group.pivot(index='subject', columns='model', values='paired_loss')
    summarize(wide['T'] - wide['G'], 'T_minus_G_loss', 'T-G', roi, kind, rate)
result = pd.DataFrame(rows)
assert len(result) == 80
result.to_csv(OUT / 'bootstrap_intervals.csv', index=False)
for family in result.family.unique():
    print('\n===', family, '===')
    print(result.loc[result.family.eq(family), ['model', 'roi', 'kind', 'rate', 'mean', 'mean_ci_low', 'mean_ci_high', 'median', 'positive_count']].round(6).to_string(index=False))
(OUT / 'uncertainty_notes.txt').write_text(
    '20,000 percentile bootstrap resamples of 21 participants; seeds averaged within participant first.\n'
    'Intervals conditional on the single shared story and the five realized corruption seeds.\n'
    'All contrasts computed within participant before aggregation. Positive contrasts indicate larger loss for the first condition.\n'
    '80 pointwise intervals; no multiplicity adjustment. Exploratory estimates, not familywise significance tests.\n'
    'Negative loss means improved held-out prediction, not a causal benefit of transcription errors.\n'
)
print('\nSaved 80 pointwise bootstrap intervals. These are exploratory, not multiplicity-adjusted tests.')
