"""Plot actual transcript substitution experiments, including original lower rates."""
from pathlib import Path
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/stats402_high_rate_mpl')
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/evaluation'
table=pd.read_csv(OUT/'inference.csv')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
rois=['left_pMTG','left_AG','left_Heschl','right_Heschl']
names=['Left posterior MTG','Left angular gyrus','Left Heschl','Right Heschl']
for key,lo,hi,label,name,factor in [
    ('mean_loss','loss_ci_low','loss_ci_high','Mean $R^2$ loss (positive = worse)','high_rate_prediction_loss',1),
    ('mean_relative_mse_increase','relative_ci_low','relative_ci_high','Mean relative test MSE increase (%)','high_rate_relative_mse',100)]:
    fig,axes=plt.subplots(2,2,figsize=(9,6),sharex=True)
    for ax,roi,title in zip(axes.flat,rois,names):
        for model,color,marker in [('G','#206c9e','o'),('T','#c46225','s')]:
            g=table[(table.model==model)&(table.roi==roi)].sort_values('actual_eligible_rate')
            x=np.r_[0,g.actual_eligible_rate.to_numpy()*100]
            y=np.r_[0,g[key].to_numpy()*factor]
            low=np.r_[0,g[lo].to_numpy()*factor];high=np.r_[0,g[hi].to_numpy()*factor]
            ax.plot(x,y,color=color,marker=marker,label='GloVe' if model=='G' else 'GPT-2',ms=4)
            ax.fill_between(x,low,high,color=color,alpha=.13)
        ax.axhline(0,color='.4',lw=.8)
        if factor==100:ax.axhline(10,color='.35',ls='--',lw=1,label='Exploratory 10% MSE margin')
        ax.set_title(title);ax.grid(alpha=.15);ax.set_xticks([0,15,30,50,75,100]);ax.set_xlim(-2,102)
    handles,labels=axes.flat[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',ncol=len(labels),frameon=False)
    fig.supxlabel('Substituted words (% of 2,912 eligible positions)')
    fig.supylabel(label)
    fig.tight_layout(rect=(.02,.03,1,.91))
    fig.savefig(OUT/f'{name}.pdf',bbox_inches='tight')
    fig.savefig(OUT/f'{name}.png',dpi=200,bbox_inches='tight')
    plt.close(fig)
print('Saved loss and operational-margin figures. Shading is pointwise 95% bootstrap uncertainty.')
