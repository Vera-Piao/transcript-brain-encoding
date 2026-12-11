"""Independent archived-prediction scoring and lineage checks, without fitting."""
import hashlib,json
import joblib
import numpy as np
import pandas as pd
from common import ROOT,M2,M3,OUT,ROIS

def run():
    scores=pd.read_csv(OUT/'pathways/scores.csv')
    assert len(scores)==30240 and not scores.duplicated(['scheme','model','subject','roi','pathway','condition']).any()
    assert scores.groupby(['scheme','model','subject','roi','pathway','rate']).seed.nunique().eq(5).all()
    tables={k:g.set_index(['condition','roi','pathway']) for k,g in scores.groupby(['scheme','model','subject'])}
    worst_loss=0.;worst_gain=0.
    for path in sorted((OUT/'pathways').glob('*_predictions.npz')):
        if path.name.startswith('AL_'):continue
        scheme,model,subject=path.stem.split('_')[:3]
        p=np.load(path);al=np.load(OUT/f'pathways/AL_{subject}_predictions.npz')
        assert np.array_equal(p['actual'],al['actual']) and np.array_equal(p['frame'],al['frame']) and np.array_equal(p['fold'],al['fold'])
        assert np.array_equal(p['conditions'],al['conditions'])
        y=p['actual'];den=p['denominator']
        rref=1-np.square(y-p['reference']).sum(axis=0)/den
        alref=1-np.square(y-al['reference']).sum(axis=0)/den
        alnoisy=1-np.square(y[None]-al['lexical_only']).sum(axis=1)/den
        assert np.allclose(p['joint'],p['embedding_only']+p['lexical_only']-p['reference'][None],atol=1e-9,rtol=0)
        for pathway in ['embedding_only','lexical_only','joint']:
            r2=1-np.square(y[None]-p[pathway]).sum(axis=1)/den
            expected=(rref-r2).ravel()
            gain=r2-(alref[None] if pathway=='embedding_only' else alnoisy)
            change=gain-(rref-alref)[None]
            lookup=tables[(scheme,model,subject)]
            observed=[];observed_gain=[]
            for c in p['conditions']:
                for roi in ROIS:
                    row=lookup.loc[(str(c),roi,pathway)]
                    observed.append(row.paired_loss);observed_gain.append(row.change_in_gain)
            worst_loss=max(worst_loss,float(np.max(np.abs(np.array(observed)-expected))))
            worst_gain=max(worst_gain,float(np.max(np.abs(np.array(observed_gain)-change.ravel()))))
    assert worst_loss<1e-12 and worst_gain<1e-12
    # Shared embedding-only scores must reproduce all previously evaluated random conditions.
    old=pd.read_csv(ROOT.parent/'high_error/outputs/evaluation/all_rates_scores.csv')
    new=scores[(scores.scheme=='shared')&(scores.pathway=='embedding_only')]
    paired=new.merge(old,on=['model','subject','roi','condition','seed'],suffixes=('_new','_old'),validate='one_to_one')
    assert len(paired)==5040
    old_difference=float(np.max(np.abs(paired.paired_loss_new-paired.paired_loss_old)))
    assert old_difference<1e-7
    checks=pd.read_csv(OUT/'pathways/reproduction_checks.csv')
    train_checks=pd.read_csv(OUT/'reference/reproduction_checks.csv')
    assert len(checks)==420 and len(train_checks)==315
    inner=pd.read_csv(OUT/'reference/inner_validation_comparison.csv')
    assert len(inner)==1260
    assert (inner.best_separate_sse<=inner.best_off_sse+1e-7).all()
    assert (inner.best_separate_sse<=inner.best_shared_sse+1e-7).all()
    params=pd.read_csv(OUT/'reference/parameters.csv')
    assert len(params)==1260
    for model in ['G','T','Q']:
        paths=list((ROOT/f'models/separate/{model}').glob('sub-*_fold-*.joblib'))
        assert len(paths)==105
        for path in paths:
            f=joblib.load(path)
            for r in f['roi_models']:
                if r['embedding_excluded']:assert np.all(r['beta'][101:]==0)
    inference=pd.read_csv(OUT/'rq_inference.csv')
    assert len(inference)==92 and not inference.contrast_id.duplicated().any()
    assert dict(inference.groupby('rq').size())=={'RQ1':24,'RQ2':48,'RQ3':20}
    # Independently verify Holm monotonic step-down arithmetic.
    p=inference.p_signflip.to_numpy();order=np.argsort(p)
    cumulative=0.;manual=np.empty(92)
    for rank,index in enumerate(order):
        cumulative=max(cumulative,(92-rank)*p[index]);manual[index]=min(1.,cumulative)
    assert np.allclose(manual,inference.p_holm_92,rtol=0,atol=1e-14)
    summary=dict(n_new_outer_models=315,n_new_roi_fits=1260,n_text_conditions=30,n_schemes=2,
        n_pathway_scores=30240,n_primary_contrasts=92,
        optimized_solver_checked_against_direct_cholesky=True,baseline_and_shared_models_reproduced=True,
        max_original_reference_reproduction_error=float(train_checks.original_reference_difference.max()),
        max_off_baseline_error=float(train_checks.off_baseline_difference.max()),
        max_frozen_evaluation_reproduction_error=float(checks.reference_difference.max()),
        max_joint_direct_prediction_error=float(checks.joint_direct_difference.max()),
        max_archive_loss_error=worst_loss,max_archive_gain_change_error=worst_gain,
        max_previous_embedding_only_loss_error=old_difference,
        primary_sample='All 21 participants',
        design_sha256=hashlib.sha256((ROOT/'design.json').read_bytes()).hexdigest(),
        source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in ROOT.glob('*.py')})
    (OUT/'verification.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))

if __name__=='__main__':run()
