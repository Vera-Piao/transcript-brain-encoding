"""Visualize saved diagnostic results, without additional fitting or tests."""
from pathlib import Path
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/stats402_stress_mpl')
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
table=pd.read_csv(ROOT/'outputs/inference.csv')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
rois=['left_pMTG','left_AG','left_Heschl','right_Heschl']
names=['Left pMTG','Left AG','Left Heschl','Right Heschl']
fig,axes=plt.subplots(1,3,figsize=(10,3.3),sharex=True,sharey=True)
for ax,model,title in zip(axes,['G','T','Q'],['GloVe','GPT-2','Qwen']):
    for c,color,offset,label in [('embedding_ablation','#206c9e',-.10,'Remove embedding contribution'),('embedding_time_permutation','#c46225',.10,'Permute TR embeddings')]:
        g=table[(table.model==model)&(table.condition==c)].set_index('roi').loc[rois]
        ax.errorbar(g.mean_loss,np.arange(4)+offset,xerr=np.vstack([g.mean_loss-g.ci_low,g.ci_high-g.mean_loss]),fmt='o',color=color,capsize=3,label=label)
    ax.axvline(0,color='.4',ls='--',lw=.8)
    ax.grid(axis='x',alpha=.15)
    ax.set_title(title)
    ax.set_xlabel('Mean $R^2$ loss (positive = worse)')
axes[0].set_yticks(np.arange(4),names);axes[0].invert_yaxis()
handles,labels=axes[0].get_legend_handles_labels()
fig.legend(handles,labels,loc='lower center',ncol=2,frameon=False)
fig.subplots_adjust(left=.12,right=.99,top=.87,bottom=.29,wspace=.15)
fig.savefig(ROOT/'outputs/embedding_stress.pdf',bbox_inches='tight')
fig.savefig(ROOT/'outputs/embedding_stress.png',dpi=200,bbox_inches='tight')
print('Saved diagnostic figures.')
