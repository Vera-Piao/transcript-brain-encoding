"""Plot participant seed means and pointwise participant-bootstrap intervals."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'outputs/formal_evaluation'
OUT = ROOT / 'outputs/figures'
OUT.mkdir(parents=True, exist_ok=True)
table = pd.read_csv(SOURCE / 'participant_seed_means.csv')
intervals = pd.read_csv(SOURCE / 'bootstrap_intervals.csv')
rois = [('left_pMTG', 'Left posterior MTG'), ('left_AG', 'Left angular gyrus'),
        ('left_Heschl', 'Left Heschl'), ('right_Heschl', 'Right Heschl')]
colors = {'G': '#2676B5', 'T': '#D56321'}
labels = {'G': 'GloVe', 'T': 'GPT-2'}
styles = {'random': '-', 'content': '--'}
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                     'pdf.fonttype': 42, 'ps.fonttype': 42})

for metric, filename, ylabel in [
    ('paired_loss', 'formal_prediction_loss', r'Prediction loss: $R^2_{reference}-R^2_{perturbed}$'),
    ('prediction_shift_rmse', 'formal_prediction_shift', 'Prediction shift RMSE (ROI signal units)')]:
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.4), sharex=True)
    stats = []
    for ax, (roi, title) in zip(axes.flat, rois):
        for model in ('G', 'T'):
            for kind in ('random', 'content'):
                means, lows, highs = [0.], [0.], [0.]
                for rate in (.05, .15):
                    group = table.loc[table.roi.eq(roi) & table.model.eq(model) & table.kind.eq(kind) & table.rate.eq(rate)].sort_values('subject')
                    assert len(group) == 21
                    x = group[metric].to_numpy()
                    if metric == 'paired_loss':
                        row = intervals.loc[intervals.family.eq('loss') & intervals.roi.eq(roi) & intervals.model.eq(model) & intervals.kind.eq(kind) & intervals.rate.eq(rate)]
                        assert len(row) == 1
                        lo, hi = float(row.iloc[0].mean_ci_low), float(row.iloc[0].mean_ci_high)
                    else:
                        rng = np.random.default_rng(20261205)
                        index = rng.integers(0, 21, size=(20000, 21))
                        lo, hi = np.quantile(x[index].mean(axis=1), [.025, .975])
                    mean = float(x.mean())
                    means.append(mean)
                    lows.append(lo)
                    highs.append(hi)
                    stats.append(dict(metric=metric, roi=roi, model=model, kind=kind, rate=rate, mean=mean, ci_low=lo, ci_high=hi))
                offset = {('G', 'random'): -.45, ('G', 'content'): -.15, ('T', 'random'): .15, ('T', 'content'): .45}[(model, kind)]
                xs = np.array([0., 5., 15.])
                ax.plot(xs, means, color=colors[model], linestyle=styles[kind], alpha=.85, linewidth=1.3)
                # Small offsets separate pointwise confidence intervals; lines use nominal rates.
                ax.vlines(xs[1:] + offset, lows[1:], highs[1:], color=colors[model], linewidth=1.2)
                ax.plot(xs[1:] + offset, means[1:], 'o' if kind == 'random' else 's', color=colors[model], markersize=4,
                        label=f'{labels[model]}, {kind}')
        ax.axhline(0, color='0.4', linewidth=.8)
        ax.set_title(title)
        ax.set_xticks([0, 5, 15])
        ax.set_xlim(-1, 16)
        ax.grid(axis='y', alpha=.2)
        ax.ticklabel_format(axis='y', style='sci', scilimits=(-3, 3))
    handles, legend_labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc='upper center', ncol=2, frameon=False)
    fig.supxlabel('Substitutions (% of 2,912 eligible positions)')
    fig.supylabel(ylabel)
    fig.tight_layout(rect=(.04, .04, 1, .9))
    for suffix in ('png', 'pdf'):
        fig.savefig(OUT / f'{filename}.{suffix}', dpi=220, bbox_inches='tight')
    pd.DataFrame(stats).to_csv(OUT / f'{filename}_statistics.csv', index=False)
    plt.close(fig)
    print('Saved:', filename + '.png / .pdf')
(OUT / 'formal_figure_captions.txt').write_text(
    'Prediction loss: Mean within-participant R2 loss after averaging five corruption seeds. Positive values indicate worse prediction. '
    'Bars show pointwise 95% percentile participant-bootstrap intervals (20,000 resamples; n=21), conditional on one story and the five realized seeds. '
    'Intervals are not adjusted for multiple comparisons. Nominal 5% and 15% rates correspond to 145 and 436 substitutions, or 4.38% and 13.18% of timed words. '
    'Zero-rate points equal zero by definition and are not independently estimated. Small horizontal offsets separate interval bars.\n\n'
    'Prediction shift: RMSE between perturbed and reference predictions, averaged across seeds within participant and then across participants. '
    'Bars show the same type of participant-bootstrap interval. Units are those of the extracted ROI signals; magnitudes should not be compared directly across ROIs. '
    'A prediction shift measures sensitivity, not necessarily reduced accuracy.\n'
)
print('Saved captions and numerical plot data. No models fitted.')
