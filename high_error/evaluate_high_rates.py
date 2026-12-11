"""Evaluate real high-rate transcript substitutions with original frozen G/T models."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parent
M2=ROOT.parent/'preprocessing'
M3=ROOT.parent/'reference'
OUT=ROOT/'outputs/evaluation'
OUT.mkdir(exist_ok=True)
ROIS=['left_pMTG','left_AG','left_Heschl','right_Heschl']
design=json.loads((ROOT/'design.json').read_text())

def run():
    folders=sorted((ROOT/'outputs/corruptions').glob('*/manifest.json'))
    assert len(folders)==20
    manifests=[json.loads(p.read_text()) for p in folders]
    assert {m['rate_label'] for m in manifests}=={'30pct','50pct','75pct','maxpct'}
    assert all(m['eligible_positions']==2912 and m['full_text_token_audit_passed'] and m['original_15pct_changes_preserved'] for m in manifests)
    assert all(m['substitutions']==2912 for m in manifests if m['rate_label']=='maxpct')
    base=np.column_stack([np.load(M2/'data/processed/acoustic_design.npz')['X'],np.load(M2/'data/processed/lexical_design.npz')['X']])
    inputs=sorted((M2/'data/processed').glob('sub-*_model_inputs.npz'))
    reference_scores=pd.read_csv(M3/'outputs/reference/scores.csv').set_index(['model','subject','roi'])
    rows=[];checks=[]
    for model,name in [('G','glove'),('T','gpt2')]:
        ref=np.load(M2/f'data/processed/{name}_reference.npz')
        Eref=ref['tr_vectors']
        embeddings=[]
        for path,manifest in zip(folders,manifests):
            folder=path.parent
            meta=json.loads((folder/'embedding_metadata.json').read_text())
            assert meta['manifest_sha256']==hashlib.sha256(path.read_bytes()).hexdigest()
            assert meta['no_refitting'] and meta['hidden_state_index']==8 and meta['context_tokens']==32
            with np.load(folder/f'{name}_perturbed.npz') as data:
                assert np.array_equal(data['word_frames'],ref['word_frames'])
                embeddings.append(data['tr_vectors'].copy())
        for k,path in enumerate(inputs,1):
            subject=path.name.split('_')[0]
            data=np.load(path);Y,C=data['Y'],data['C']
            assert list(data['roi_names'])==ROIS
            denominator=np.zeros(4)
            actual_parts=[];ref_parts=[];pred_parts=[];frame_parts=[];fold_parts=[]
            for fold in range(1,6):
                f=joblib.load(M3/f'models/reference/{model}/{subject}_fold-{fold}.joblib')
                tr,te=f['train_frames'],f['test_frames']
                split=np.load(M3/f'splits/{subject}_fold-{fold}.npz')
                assert np.array_equal(tr,split['train']) and np.array_equal(te,split['test'])
                beta=np.column_stack([r['beta'] for r in f['roi_models']])
                def predict(E):
                    reduced=f['pca'].transform(E)
                    lag=np.column_stack([reduced[te-d] for d in f['delays']]).astype(np.float64)
                    X=np.column_stack([base[te],lag])
                    Z=np.column_stack([f['confound_scaler'].transform(C[te]),f['stimulus_scaler'].transform(X)])-f['zmean']
                    pred=(Z @ beta)*f['ysd']+f['ymean']
                    assert np.isfinite(pred).all()
                    return pred
                reference=predict(Eref)
                delta=float(np.max(np.abs(reference-f['reference_prediction'])))
                assert np.allclose(reference,f['reference_prediction'],atol=1e-7,rtol=1e-7)
                checks.append(dict(model=model,subject=subject,fold=fold,max_difference=delta))
                predictions=np.stack([predict(E) for E in embeddings])
                actual_parts.append(Y[te]);ref_parts.append(reference);pred_parts.append(predictions)
                frame_parts.append(te);fold_parts.append(np.full(len(te),fold))
                denominator+=np.sum((Y[te]-Y[tr].mean(axis=0))**2,axis=0)
            actual=np.concatenate(actual_parts);reference=np.concatenate(ref_parts);predictions=np.concatenate(pred_parts,axis=1)
            ref_sse=np.sum((actual-reference)**2,axis=0)
            sse=np.sum((actual[None]-predictions)**2,axis=1)
            r2ref=1-ref_sse/denominator;r2=1-sse/denominator
            assert np.allclose(r2ref,[reference_scores.loc[(model,subject,roi),'r2'] for roi in ROIS],rtol=1e-7,atol=1e-7)
            for c,m in enumerate(manifests):
                for j,roi in enumerate(ROIS):
                    rows.append(dict(model=model,subject=subject,roi=roi,condition=m['condition'],seed=m['seed'],
                        rate=m['actual_eligible_rate'],requested_rate=m['requested_rate'],substitutions=m['substitutions'],timed_word_rate=m['timed_word_rate'],
                        reference_r2=r2ref[j],perturbed_r2=r2[c,j],paired_loss=r2ref[j]-r2[c,j],
                        reference_mse=ref_sse[j]/len(actual),perturbed_mse=sse[c,j]/len(actual),relative_mse_increase=sse[c,j]/ref_sse[j]-1,
                        prediction_shift_rmse=float(np.sqrt(np.mean((predictions[c,:,j]-reference[:,j])**2))),
                        n_test=len(actual),denominator=denominator[j]))
            np.savez_compressed(OUT/f'{model}_{subject}_predictions.npz',conditions=np.array([m['condition'] for m in manifests]),
                frame=np.concatenate(frame_parts),fold=np.concatenate(fold_parts),roi_names=np.array(ROIS),actual=actual,reference=reference,perturbed=predictions,denominator=denominator)
            pd.DataFrame(rows).to_csv(OUT/'scores.csv',index=False)
            print('Scored',model,k,'/21',subject,flush=True)
    assert len(rows)==3360
    pd.DataFrame(checks).to_csv(OUT/'reference_reproduction_checks.csv',index=False)
    summarize(pd.DataFrame(rows))

def summarize(high):
    old=pd.read_csv(M3/'outputs/formal_evaluation/scores.csv')
    old=old[old.kind=='random'].copy()
    old['relative_mse_increase']=old.paired_loss/(1-old.reference_r2)
    old['substitutions']=old.rate.map({.05:145,.15:436})
    old['requested_rate']=old.rate
    old['timed_word_rate']=old.substitutions/3309
    old['rate']=old.substitutions/2912
    use=['model','subject','roi','condition','seed','rate','requested_rate','substitutions','timed_word_rate','reference_r2','perturbed_r2','paired_loss','relative_mse_increase','prediction_shift_rmse','n_test']
    scores=pd.concat([old[use],high[use]],ignore_index=True)
    assert not scores.duplicated(['model','subject','roi','requested_rate','seed']).any()
    assert (scores.groupby(['model','subject','roi','requested_rate']).seed.nunique()==5).all()
    scores.to_csv(OUT/'all_rates_scores.csv',index=False)
    part=scores.groupby(['model','subject','roi','requested_rate'],as_index=False)[
        ['rate','substitutions','timed_word_rate','reference_r2','perturbed_r2','paired_loss','relative_mse_increase','prediction_shift_rmse','n_test']].mean()
    part.to_csv(OUT/'participant_seed_means.csv',index=False)
    subjects=sorted(part.subject.unique())
    labels=[];loss_vectors=[];relative_vectors=[]
    for (model,roi,rate),g in part.groupby(['model','roi','requested_rate']):
        g=g.set_index('subject').reindex(subjects)
        assert len(g)==21
        labels.append(dict(model=model,roi=roi,requested_rate=rate,actual_eligible_rate=g.rate.iloc[0],substitutions=int(g.substitutions.iloc[0]),timed_word_rate=g.timed_word_rate.iloc[0],
            n=21,mean_reference_r2=g.reference_r2.mean(),median_reference_r2=g.reference_r2.median(),mean_perturbed_r2=g.perturbed_r2.mean(),median_perturbed_r2=g.perturbed_r2.median(),
            median_loss=g.paired_loss.median(),positive_loss_count=int((g.paired_loss>0).sum()),median_relative_mse_increase=g.relative_mse_increase.median(),mean_prediction_shift_rmse=g.prediction_shift_rmse.mean()))
        loss_vectors.append(g.paired_loss.to_numpy());relative_vectors.append(g.relative_mse_increase.to_numpy())
    L=np.column_stack(loss_vectors);R=np.column_stack(relative_vectors)
    assert L.shape==R.shape==(21,48)
    tests=np.column_stack([L,R-.10]);obs=tests.mean(axis=0)
    rng=np.random.default_rng(design['signflip_seed']);count=np.zeros(96,int);n=99999
    for start in range(0,n,5000):
        signs=rng.choice([-1.,1.],size=(min(5000,n-start),21))
        count+=(signs @ tests/21>=obs[None]-1e-15).sum(axis=0)
    p=(count+1)/(n+1)
    def holm(p):
        order=np.argsort(p);out=np.empty_like(p);out[order]=np.minimum(1,np.maximum.accumulate((len(p)-np.arange(len(p)))*p[order]));return out
    corrected=holm(p)
    rng=np.random.default_rng(design['bootstrap_seed']);indices=rng.integers(0,21,size=(20000,21))
    blo=L[indices].mean(axis=1);bre=R[indices].mean(axis=1)
    result=pd.DataFrame(labels)
    result['mean_loss']=L.mean(axis=0);result['loss_ci_low'],result['loss_ci_high']=np.quantile(blo,[.025,.975],axis=0)
    result['mean_relative_mse_increase']=R.mean(axis=0);result['relative_ci_low'],result['relative_ci_high']=np.quantile(bre,[.025,.975],axis=0)
    result['p_deterioration']=p[:48];result['p_holm96_deterioration']=corrected[:48]
    result['p_above_10pct_mse']=p[48:];result['p_holm96_above_10pct_mse']=corrected[48:]
    result['supported_operational_failure']=(result.mean_relative_mse_increase>.10)&(result.p_holm96_above_10pct_mse<.05)
    result.to_csv(OUT/'inference.csv',index=False)
    thresholds=[]
    for (model,roi),g in result.groupby(['model','roi']):
        g=g.sort_values('requested_rate')
        passing=g[g.supported_operational_failure]
        if len(passing):
            first=passing.iloc[0];previous=g[g.requested_rate<first.requested_rate]
            lower=float(previous.iloc[-1].actual_eligible_rate) if len(previous) else 0.
            thresholds.append(dict(model=model,roi=roi,supported_crossing=True,first_tested_rate=float(first.actual_eligible_rate),previous_tested_rate=lower,timed_word_rate=float(first.timed_word_rate)))
        else:thresholds.append(dict(model=model,roi=roi,supported_crossing=False,first_tested_rate=np.nan,previous_tested_rate=np.nan,timed_word_rate=np.nan))
    pd.DataFrame(thresholds).to_csv(OUT/'operational_thresholds.csv',index=False)
    notes=dict(design=design,primary_family=96,tests='One-sided participant sign flips; symmetry of centered paired differences under the boundary null assumed.',
        intervals='Pointwise percentile bootstrap, conditional on this story and five realized seeds. Not multiplicity-adjusted intervals.',
        threshold='10% relative MSE margin is an exploratory convention, not a validated failure boundary. Non-crossing is not equivalence or proof of robustness.',
        rate='Nominal rates use 2912 eligible positions. Actual rates and timed-word fractions reported.',
        no_refitting=True,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (OUT/'analysis_notes.json').write_text(json.dumps(notes,indent=2))
    print('\n=== All rate results ===\n',result[['model','roi','requested_rate','mean_loss','mean_relative_mse_increase','relative_ci_low','relative_ci_high','p_holm96_deterioration','p_holm96_above_10pct_mse']].round(6).to_string(index=False),flush=True)
    print('\n=== Operational threshold crossings ===\n',pd.DataFrame(thresholds).to_string(index=False),flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1):run()
