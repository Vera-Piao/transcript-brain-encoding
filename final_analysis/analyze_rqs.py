"""Fixed 92-contrast exploratory inference and descriptive dose curves."""
import hashlib,json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from settings import ROOT,M3,Q,OUT,ROIS

def run():
    design=json.loads((ROOT/'design.json').read_text())
    old=pd.read_csv(Q/'outputs/reference/all_reference_scores.csv')
    baseline=old[old.model=='AL'][['subject','roi','r2']].rename(columns={'r2':'baseline_r2'})
    shared=old[old.model.isin(['G','T','Q'])][['model','subject','roi','r2']].copy();shared['scheme']='shared'
    separate=pd.read_csv(OUT/'reference/scores.csv')
    reference=pd.concat([shared,separate[['scheme','model','subject','roi','r2']]],ignore_index=True)
    reference=reference.merge(baseline,on=['subject','roi'],validate='many_to_one')
    reference['gain']=reference.r2-reference.baseline_r2
    assert len(reference)==504 and not reference.duplicated(['scheme','model','subject','roi']).any()
    reference.to_csv(OUT/'reference/all_scheme_scores.csv',index=False)
    part=pd.read_csv(OUT/'pathways/participant_seed_means.csv')
    assert len(part)==6048
    subjects=sorted(reference.subject.unique());assert len(subjects)==21
    records=[];vectors=[]
    def ref(scheme,model,roi,metric='r2'):
        g=reference[(reference.scheme==scheme)&(reference.model==model)&(reference.roi==roi)]
        return g.set_index('subject')[metric].reindex(subjects)
    def pathway(scheme,model,roi,path,metric,rate=1.):
        g=part[(part.scheme==scheme)&(part.model==model)&(part.roi==roi)&(part.pathway==path)&(part.rate==rate)]
        assert len(g)==21
        return g.set_index('subject')[metric].reindex(subjects)
    def add(rq,kind,scheme,model,roi,values):
        values=values.reindex(subjects)
        assert len(values)==21 and values.notna().all() and np.isfinite(values).all()
        records.append(dict(contrast_id=f'{rq}:{kind}:{scheme}:{model}:{roi}',rq=rq,kind=kind,scheme=scheme,model=model,roi=roi))
        vectors.append(values.to_numpy())
    for scheme in ['shared','separate']:
        for model in ['G','T','Q']:
            for roi in ROIS:add('RQ1','clean_increment',scheme,model,roi,ref(scheme,model,roi,'gain'))
    for scheme in ['shared','separate']:
        for model in ['G','T']:
            for roi in ROIS:
                add('RQ2','joint_loss_at_max',scheme,model,roi,pathway(scheme,model,roi,'joint','paired_loss'))
                add('RQ2','joint_gain_change_at_max',scheme,model,roi,pathway(scheme,model,roi,'joint','change_in_gain'))
                add('RQ2','added_lexical_loss_at_max',scheme,model,roi,pathway(scheme,model,roi,'joint','paired_loss')-pathway(scheme,model,roi,'embedding_only','paired_loss'))
    for model in ['G','T','Q']:
        for roi in ROIS:add('RQ3','clean_separate_minus_shared','difference',model,roi,ref('separate',model,roi)-ref('shared',model,roi))
    for model in ['G','T']:
        for roi in ROIS:add('RQ3','joint_loss_separate_minus_shared_at_max','difference',model,roi,pathway('separate',model,roi,'joint','paired_loss')-pathway('shared',model,roi,'joint','paired_loss'))
    X=np.column_stack(vectors);assert X.shape==(21,92)
    result=pd.DataFrame(records);assert not result.contrast_id.duplicated().any()
    result['n']=21;result['mean']=X.mean(axis=0);result['median']=np.median(X,axis=0);result['positive_count']=(X>0).sum(axis=0)
    rng=np.random.default_rng(design['signflip_seed']);count=np.zeros(92,int);n=99999
    for begin in range(0,n,5000):
        signs=rng.choice([-1.,1.],size=(min(5000,n-begin),21))
        count+=(np.abs(signs@X/21)>=np.abs(X.mean(axis=0))[None]-1e-15).sum(axis=0)
    p=(count+1)/(n+1);order=np.argsort(p);adjusted=np.empty_like(p)
    adjusted[order]=np.minimum(1,np.maximum.accumulate((92-np.arange(92))*p[order]))
    result['p_signflip']=p;result['p_holm_92']=adjusted;result['holm_below_005']=adjusted<.05
    rng=np.random.default_rng(design['bootstrap_seed']);indices=rng.integers(0,21,size=(20000,21))
    boot=X[indices].mean(axis=1)
    result['ci_low'],result['ci_high']=np.quantile(boot,[.025,.975],axis=0)
    result.to_csv(OUT/'rq_inference.csv',index=False)
    pd.DataFrame(X,index=subjects,columns=result.contrast_id).rename_axis('subject').to_csv(OUT/'participant_contrasts.csv')

    # All dose curves are descriptive, with pointwise participant-bootstrap intervals.
    summaries=[]
    for keys,g in part.groupby(['scheme','model','roi','pathway','rate']):
        g=g.set_index('subject').reindex(subjects)
        row=dict(zip(['scheme','model','roi','pathway','rate'],keys))|dict(n=21,actual_eligible_rate=g.actual_eligible_rate.iloc[0],timed_word_rate=g.timed_word_rate.iloc[0])
        for metric in ['paired_loss','perturbed_gain','change_in_gain','relative_mse_increase']:
            x=g[metric].to_numpy();b=x[indices].mean(axis=1)
            row[f'mean_{metric}']=float(x.mean());row[f'median_{metric}']=float(np.median(x))
            row[f'{metric}_ci_low'],row[f'{metric}_ci_high']=np.quantile(b,[.025,.975])
        row['mean_reference_r2']=g.reference_r2.mean();row['mean_perturbed_r2']=g.perturbed_r2.mean();row['mean_matched_baseline_r2']=g.matched_baseline_r2.mean()
        summaries.append(row)
    curves=pd.DataFrame(summaries);curves.to_csv(OUT/'pathway_dose_summary.csv',index=False)
    clean_summary=[]
    for keys,g in reference.groupby(['scheme','model','roi']):
        row=dict(zip(['scheme','model','roi'],keys))
        x=g.set_index('subject').reindex(subjects).gain.to_numpy()
        b=x[indices].mean(axis=1)
        row.update(n=21,mean_r2=g.r2.mean(),median_r2=g.r2.median(),mean_gain=x.mean(),median_gain=np.median(x),positive_gain_count=int((x>0).sum()),gain_ci_low=float(np.quantile(b,.025)),gain_ci_high=float(np.quantile(b,.975)))
        clean_summary.append(row)
    pd.DataFrame(clean_summary).to_csv(OUT/'clean_gain_summary.csv',index=False)
    params=pd.read_csv(OUT/'reference/parameters.csv')
    params.groupby(['model','roi']).embedding_excluded.agg(['sum','count','mean']).to_csv(OUT/'embedding_exclusion_summary.csv')
    sensitivity=[]
    for j,record in enumerate(records):
        if record['roi']!='left_pMTG':continue
        for label,keep in [('all_21',np.ones(21,bool)),('coverage_review_19',~np.isin(subjects,['sub-057','sub-064']))]:
            sensitivity.append(record|dict(sample=label,n=int(keep.sum()),mean=float(X[keep,j].mean()),median=float(np.median(X[keep,j]))))
    pd.DataFrame(sensitivity).to_csv(OUT/'coverage_descriptive_sensitivity.csv',index=False)
    notes=dict(design=design,contrast_counts=result.groupby('rq').size().to_dict(),
        significant_counts=result.groupby('rq').holm_below_005.sum().to_dict(),
        interval_interpretation='Pointwise, not simultaneous; signs and p-values depend on the stated contrast direction.',
        script_sha256=hashlib.sha256(__import__('pathlib').Path(__file__).read_bytes()).hexdigest())
    (OUT/'analysis_notes.json').write_text(json.dumps(notes,indent=2))
    print('\n=== Clean gains over matched AL ===\n',pd.DataFrame(clean_summary).round(6).to_string(index=False),flush=True)
    print('\n=== Maximum-rate pathway losses ===\n',curves[curves.rate==1][['scheme','model','roi','pathway','mean_paired_loss','mean_change_in_gain']].round(6).to_string(index=False),flush=True)
    print('\n=== Passing global 92-test Holm ===\n',result[result.holm_below_005].round(6).to_string(index=False),flush=True)
    print('\nCounts:',result.groupby('rq').holm_below_005.agg(['size','sum']).to_string(),flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1):run()
