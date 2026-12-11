"""Scientific plots of reference gains, pathway losses, and regularization effects."""
from pathlib import Path
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/stats402_rq_mpl')
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'outputs';F=OUT/'figures';F.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
rois=['left_pMTG','left_AG','left_Heschl','right_Heschl'];names=['Left pMTG','Left AG','Left Heschl','Right Heschl']
clean=pd.read_csv(OUT/'clean_gain_summary.csv')
fig,axes=plt.subplots(1,3,figsize=(11,3.6),sharey=True,sharex=True)
for ax,model,title in zip(axes,['G','T','Q'],['GloVe','GPT-2','Qwen']):
    for scheme,color,offset in [('shared','#206c9e',-.10),('separate','#c46225',.10)]:
        g=clean[(clean.model==model)&(clean.scheme==scheme)].set_index('roi').loc[rois]
        ax.errorbar(g.mean_gain,np.arange(4)+offset,xerr=np.vstack([g.mean_gain-g.gain_ci_low,g.gain_ci_high-g.mean_gain]),fmt='o',color=color,capsize=3,label=scheme.capitalize())
    ax.axvline(0,color='.4',lw=.8,ls='--');ax.grid(axis='x',alpha=.15);ax.set_title(title)
    ax.set_xlabel('Mean paired $R^2$ gain over AL')
axes[0].set_yticks(np.arange(4),names);axes[0].invert_yaxis()
handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=2,frameon=False)
fig.subplots_adjust(left=.11,right=.99,top=.88,bottom=.27,wspace=.16)
fig.savefig(F/'rq1_clean_increment.png',dpi=200,bbox_inches='tight');plt.close(fig)

curves=pd.read_csv(OUT/'pathway_dose_summary.csv')
colors={'embedding_only':'#c46225','lexical_only':'#6b5aa6','joint':'#206c9e'}
styles={'embedding_only':'--','lexical_only':':','joint':'-'}
labels={'embedding_only':'Embedding only','lexical_only':'Lexical only','joint':'Both paths'}
for model,title in [('G','GloVe'),('T','GPT-2')]:
    fig,axes=plt.subplots(2,4,figsize=(13,6),sharex=True)
    for row,scheme in enumerate(['shared','separate']):
        for col,roi in enumerate(rois):
            ax=axes[row,col]
            for pathway in ['embedding_only','lexical_only','joint']:
                g=curves[(curves.model==model)&(curves.scheme==scheme)&(curves.roi==roi)&(curves.pathway==pathway)].sort_values('actual_eligible_rate')
                x=np.r_[0,g.actual_eligible_rate.to_numpy()*100];y=np.r_[0,g.mean_paired_loss.to_numpy()]
                low=np.r_[0,g.paired_loss_ci_low.to_numpy()];high=np.r_[0,g.paired_loss_ci_high.to_numpy()]
                ax.plot(x,y,color=colors[pathway],ls=styles[pathway],marker='o',ms=3,label=labels[pathway])
                if pathway=='joint':ax.fill_between(x,low,high,color=colors[pathway],alpha=.12)
            ax.axhline(0,color='.4',lw=.8);ax.grid(alpha=.15);ax.set_xticks([0,30,75,100]);ax.ticklabel_format(axis='y',style='sci',scilimits=(-3,-3))
            if row==0:ax.set_title(names[col])
            if col==0:ax.set_ylabel(f'{scheme.capitalize()} penalties\nMean $R^2$ loss')
    handles,legend_labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,legend_labels,loc='upper center',ncol=3,frameon=False)
    fig.supxlabel('Substitutions (% of 2,912 eligible positions)')
    fig.subplots_adjust(top=.85,bottom=.11,left=.08,right=.99,wspace=.25,hspace=.33)
    fig.savefig(F/f'rq2_{model}_dose_pathways.png',dpi=180,bbox_inches='tight');plt.close(fig)

inf=pd.read_csv(OUT/'rq_inference.csv')
method=inf[(inf.rq=='RQ3')&(inf.kind=='clean_separate_minus_shared')]
fig,axes=plt.subplots(1,3,figsize=(11,3.3),sharey=True,sharex=True)
for ax,model,title in zip(axes,['G','T','Q'],['GloVe','GPT-2','Qwen']):
    g=method[method.model==model].set_index('roi').loc[rois]
    ax.errorbar(g['mean'],np.arange(4),xerr=np.vstack([g['mean']-g.ci_low,g.ci_high-g['mean']]),fmt='o',color='#206c9e',capsize=3)
    ax.axvline(0,color='.4',lw=.8,ls='--');ax.grid(axis='x',alpha=.15);ax.set_title(title);ax.set_xlabel('Mean $R^2$: separate minus shared')
axes[0].set_yticks(np.arange(4),names);axes[0].invert_yaxis();fig.tight_layout()
fig.savefig(F/'rq3_regularization_difference.png',dpi=200,bbox_inches='tight');plt.close(fig)
print('Saved four PNG figures. Intervals are pointwise; significance uses the fixed global 92-test family.')
