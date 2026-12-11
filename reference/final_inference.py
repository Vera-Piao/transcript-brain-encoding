"""Final participant-paired contrasts, pointwise bootstrap CIs, and global Holm.
These analyses were finalized after inspecting earlier results, not preregistered.
Run by the researcher; this script performs no model fitting or feature extraction.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs/final_inference'
OUT.mkdir(parents=True, exist_ok=True)
ROIS = ['left_pMTG', 'left_AG', 'left_Heschl', 'right_Heschl']
reference = pd.read_csv(ROOT / 'outputs/reference/scores.csv')
subjects = sorted(reference.subject.unique())
assert len(subjects) == 21
assert not reference.duplicated(['subject', 'roi', 'model']).any()
ref = reference.pivot(index=['subject', 'roi'], columns='model', values='r2')
assert ref[['A', 'AL', 'G', 'T']].notna().all().all()
raw = {}
means = {}
for experiment, directory in [('main', 'formal_evaluation'), ('context', 'context_evaluation')]:
    frame = pd.read_csv(ROOT / f'outputs/{directory}/scores.csv')
    keys = ['subject', 'roi', 'model', 'kind', 'rate']
    assert not frame.duplicated(keys + ['seed']).any()
    assert (frame.groupby(keys).seed.nunique() == 5).all()
    assert set(frame.seed) == set(range(5))
    assert set(frame.subject) == set(subjects)
    raw[experiment] = frame
    means[experiment] = frame.groupby(keys, as_index=False)[['reference_r2', 'perturbed_r2', 'paired_loss', 'prediction_shift_rmse']].mean()
    assert len(means[experiment]) == 21 * 4 * 2 * 2 * 2

records, vectors = [], []

def add(family, label, values, model='', roi='', kind='', rate=np.nan):
    assert isinstance(values, pd.Series), f'{label}: expected one participant-paired Series, got {type(values).__name__}'
    values = values.reindex(subjects)
    assert values.notna().all() and len(values) == 21, label
    records.append(dict(contrast_id=f'{family}:{label}', family=family, model=model, roi=roi, kind=kind, rate=rate))
    vectors.append(values.to_numpy(dtype=float))

def select(experiment, model, roi, kind, rate, value='paired_loss'):
    f = means[experiment]
    g = f.loc[f.model.eq(model) & f.roi.eq(roi) & f.kind.eq(kind) & f.rate.eq(rate)]
    assert len(g) == 21
    return g.set_index('subject')[value]

# Reference increments, including the contextual-versus-static ranking.
for roi in ROIS:
    r = ref.xs(roi, level='roi')
    for first, second in [('G', 'AL'), ('T', 'AL'), ('T', 'G')]:
        add('reference_advantage', f'{first}-{second}/{roi}', r[first] - r[second], f'{first}-{second}', roi)

# RQ1 and location effects for the full transcript experiment; context-only RQ2.
for experiment, models in [('main', ['G', 'T']), ('context', ['T'])]:
    for model in models:
        for roi in ROIS:
            for kind in ['random', 'content']:
                for rate in [.05, .15]:
                    add(f'{experiment}_loss', f'{model}/{roi}/{kind}/{rate}', select(experiment, model, roi, kind, rate), model, roi, kind, rate)
                add(f'{experiment}_dose', f'{model}/{roi}/{kind}', select(experiment, model, roi, kind, .15) - select(experiment, model, roi, kind, .05), model, roi, kind)
            for rate in [.05, .15]:
                add(f'{experiment}_targeting', f'{model}/{roi}/{rate}', select(experiment, model, roi, 'content', rate) - select(experiment, model, roi, 'random', rate), model, roi, rate=rate)

# RQ3: language increments and T-G advantages under each corruption condition.
ranking = []
regional = []
for kind in ['random', 'content']:
    for rate in [.05, .15]:
        for roi in ROIS:
            r = ref.xs(roi, level='roi').reindex(subjects)
            g = select('main', 'G', roi, kind, rate, 'perturbed_r2')
            t = select('main', 'T', roi, kind, rate, 'perturbed_r2')
            for label, values in [('G-AL', g - r['AL']), ('T-AL', t - r['AL']), ('T-G', t - g)]:
                add('perturbed_advantage', f'{label}/{roi}/{kind}/{rate}', values, label, roi, kind, rate)
            delta = (t - g) - (r['T'] - r['G'])
            add('change_T_minus_G', f'{roi}/{kind}/{rate}', delta, 'T-G', roi, kind, rate)
            for subject in subjects:
                before = float(r.loc[subject, 'T'] - r.loc[subject, 'G'])
                after = float(t.loc[subject] - g.loc[subject])
                ranking.append(dict(subject=subject, roi=roi, kind=kind, rate=rate,
                                    reference_advantage=before, perturbed_advantage=after,
                                    change_in_advantage=after-before, numerical_sign_flip=before*after < 0))

# Regional contrasts use gains over AL, not raw R2 or raw signal-unit RMSE.
# Association mean = (left pMTG + left AG)/2; auditory mean = bilateral Heschl/2.
for model in ['G', 'T']:
    gains_ref = {roi: ref.xs(roi, level='roi')[model] - ref.xs(roi, level='roi')['AL'] for roi in ROIS}
    region_ref = (gains_ref['left_pMTG'] + gains_ref['left_AG'] - gains_ref['left_Heschl'] - gains_ref['right_Heschl']) / 2
    add('reference_regional_gain', model, region_ref, model)
    for kind in ['random', 'content']:
        for rate in [.05, .15]:
            gains = {roi: select('main', model, roi, kind, rate, 'perturbed_r2') - ref.xs(roi, level='roi')['AL'] for roi in ROIS}
            region = (gains['left_pMTG'] + gains['left_AG'] - gains['left_Heschl'] - gains['right_Heschl']) / 2
            add('perturbed_regional_gain', f'{model}/{kind}/{rate}', region, model, kind=kind, rate=rate)
            add('change_regional_gain', f'{model}/{kind}/{rate}', region-region_ref, model, kind=kind, rate=rate)
            for subject in subjects:
                regional.append(dict(subject=subject, model=model, kind=kind, rate=rate,
                                     reference_regional_gain=float(region_ref.loc[subject]),
                                     perturbed_regional_gain=float(region.loc[subject]),
                                     change_regional_gain=float((region-region_ref).loc[subject])))

result = pd.DataFrame(records)
assert not result.contrast_id.duplicated().any()
X = np.column_stack(vectors)  # participants x contrasts
assert X.shape == (21, 190)
observed = X.mean(axis=0)
# Conditional paired sign-flip tests of zero mean; symmetric-difference assumption.
# Shared signs preserve the dependence of contrasts within each participant.
N_PERMUTATIONS = 99999
rng = np.random.default_rng(20261206)
exceed = np.zeros(X.shape[1], dtype=int)
with threadpool_limits(limits=1):
    for begin in range(0, N_PERMUTATIONS, 5000):
        batch = min(5000, N_PERMUTATIONS-begin)
        signs = rng.choice(np.array([-1., 1.]), size=(batch, len(subjects)))
        simulated = signs @ X / len(subjects)
        exceed += (np.abs(simulated) >= np.abs(observed)[None, :] - 1e-15).sum(axis=0)
    p = (exceed + 1) / (N_PERMUTATIONS + 1)
    ordering = np.argsort(p)
    adjusted = np.empty_like(p)
    adjusted[ordering] = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[ordering]))
    rng = np.random.default_rng(20261205)
    boot_means = []
    for _ in range(20):
        index = rng.integers(0, len(subjects), size=(1000, len(subjects)))
        boot_means.append(X[index].mean(axis=1))
    boot = np.concatenate(boot_means)
result['n'] = len(subjects)
result['mean'] = observed
result['median'] = np.median(X, axis=0)
result['ci_low'] = np.quantile(boot, .025, axis=0)
result['ci_high'] = np.quantile(boot, .975, axis=0)
result['positive_count'] = (X > 0).sum(axis=0)
result['p_signflip'] = p
result['p_holm_global'] = adjusted
result['holm_below_005'] = adjusted < .05
result.to_csv(OUT / 'all_contrasts.csv', index=False)
pd.DataFrame(X, index=subjects, columns=result.contrast_id).rename_axis('subject').to_csv(OUT / 'participant_contrasts.csv')
pd.DataFrame(ranking).to_csv(OUT / 'model_ranking_participant_changes.csv', index=False)
pd.DataFrame(regional).to_csv(OUT / 'regional_gain_participant_changes.csv', index=False)

# Supported group reversal requires corrected evidence on opposite sides before and after.
reversals = []
for roi in ROIS:
    before = result.loc[result.contrast_id.eq(f'reference_advantage:T-G/{roi}')].iloc[0]
    for kind in ['random', 'content']:
        for rate in [.05, .15]:
            after = result.loc[result.contrast_id.eq(f'perturbed_advantage:T-G/{roi}/{kind}/{rate}')].iloc[0]
            change = result.loc[result.contrast_id.eq(f'change_T_minus_G:{roi}/{kind}/{rate}')].iloc[0]
            group = pd.DataFrame(ranking)
            sub = group.loc[group.roi.eq(roi) & group.kind.eq(kind) & group.rate.eq(rate)]
            reversals.append(dict(roi=roi, kind=kind, rate=rate,
                                  reference_mean_advantage=before['mean'], perturbed_mean_advantage=after['mean'],
                                  mean_change=change['mean'], change_p_holm=change.p_holm_global,
                                  participant_numerical_flip_count=int(sub.numerical_sign_flip.sum()),
                                  supported_group_reversal=bool(before.p_holm_global < .05 and after.p_holm_global < .05 and before['mean'] * after['mean'] < 0)))
pd.DataFrame(reversals).to_csv(OUT / 'model_ranking_stability_summary.csv', index=False)
notes = dict(n_participants=21, n_contrasts=len(result), n_signflips=N_PERMUTATIONS,
             signflip_seed=20261206, bootstrap_resamples=20000, bootstrap_seed=20261205,
             multiplicity='One global Holm family across all 190 listed contrasts; two-sided tests.',
             assumptions='Participant paired sign flips assume symmetric differences under the zero-mean null. Participants are resampled conditional on one shared story and the five realized corruption seeds.',
             development_status='Contrast list finalized after inspection of earlier results. Exploratory, not preregistered or an independent confirmatory replication.',
             intervals='Pointwise percentile 95% bootstrap intervals; not simultaneous. Holm decisions use adjusted p values, not whether these intervals cross zero.',
             regional_definition='Mean of left pMTG and left AG gains over AL minus mean of bilateral Heschl gains over AL.',
             context='GloVe context control is deterministic zero and excluded from inferential testing. Target representation effects are not replicated across participants.',
             supported_reversal='Both before and after T-G mean advantages must pass global Holm in opposite directions. Numerical sign flips alone are not supported reversals.')
(OUT / 'analysis_notes.json').write_text(json.dumps(notes, indent=2))
columns = ['family', 'model', 'roi', 'kind', 'rate', 'mean', 'ci_low', 'ci_high', 'p_holm_global']
print('\n=== Counts after global Holm correction ===')
print(result.groupby('family').agg(n_tests=('contrast_id','size'), n_holm_below_005=('holm_below_005','sum')).to_string())
print('\n=== Contrasts with Holm-adjusted p < 0.05 ===')
print(result.loc[result.holm_below_005, columns].round(6).to_string(index=False))
print('\n=== GPT-2 minus GloVe ranking stability ===')
print(pd.DataFrame(reversals).round(6).to_string(index=False))
print('\n=== Context-only GPT-2 losses ===')
print(result.loc[result.family.eq('context_loss'), columns].round(6).to_string(index=False))
print('\nSaved all 190 contrasts, participant values, assumptions, and stability summaries.')
