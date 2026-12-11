"""Fit independently regularized clean-reference encoders, never corrupted inputs."""
import hashlib,json,time
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from common import ROOT,M2,M3,Q,OUT,GRID,CANDIDATES,DELAYS,ROIS,embeddings,prepare,validation_losses,direct_beta,predict_prepared

def run():
    design_hash=hashlib.sha256((ROOT/'design.json').read_bytes()).hexdigest()
    rows=[];parameters=[];checks=[];inner_records=[]
    reference=OUT/'reference';reference.mkdir(exist_ok=True)
    start=time.monotonic()
    for model in ['G','T','Q']:
        E=embeddings(model)
        dest=ROOT/f'models/separate/{model}';dest.mkdir(parents=True,exist_ok=True)
        oldroot=Q if model=='Q' else M3
        for index,path in enumerate(sorted((M2/'data/processed').glob('sub-*_model_inputs.npz')),1):
            subject=path.name.split('_')[0];inp=np.load(path);Y,C=inp['Y'],inp['C']
            assert list(inp['roi_names'])==ROIS
            sse=np.zeros(4);den=np.zeros(4);all_y=[];all_pred=[];frames=[];folds=[]
            for fold in range(1,6):
                target=dest/f'{subject}_fold-{fold}.joblib'
                split=np.load(M3/f'splits/{subject}_fold-{fold}.npz');tr,te=split['train'],split['test']
                old=joblib.load(oldroot/f'models/reference/{model}/{subject}_fold-{fold}.joblib')
                al=joblib.load(M3/f'models/reference/AL/{subject}_fold-{fold}.joblib')
                if target.exists():
                    f=joblib.load(target)
                    assert f['design_sha256']==design_hash and np.array_equal(f['train_frames'],tr) and np.array_equal(f['test_frames'],te)
                    full=f['reference_prediction']
                    records=f['inner_selection_records']
                    original_diff=f['original_reference_reproduction_error']
                    baseline_diff=f['off_baseline_reproduction_error']
                else:
                    losses=np.zeros((392,4))
                    for inner in range(int(split['n_inner'])):
                        itr,iva=split[f'inner_train_{inner}'],split[f'inner_validation_{inner}']
                        p=prepare(E,itr,iva,C,Y)
                        losses+=validation_losses(p,Y[iva],check_solver=(index==1 and fold==1 and inner==0))
                    best=losses.argmin(axis=0)
                    is_off=np.isinf(CANDIDATES[:,2]);is_shared=CANDIDATES[:,1]==CANDIDATES[:,2]
                    assert np.all(losses.min(axis=0)<=losses[is_off].min(axis=0)+1e-7)
                    assert np.all(losses.min(axis=0)<=losses[is_shared].min(axis=0)+1e-7)
                    records=[dict(model=model,subject=subject,fold=fold,roi=roi,best_separate_sse=float(losses[:,j].min()),best_shared_sse=float(losses[is_shared,j].min()),best_off_sse=float(losses[is_off,j].min())) for j,roi in enumerate(ROIS)]
                    p=prepare(E,tr,te,C,Y)
                    # Shared settings must reproduce the original saved models.
                    reproduced=np.empty_like(Y[te]);off_prediction=np.empty_like(Y[te])
                    for j in range(4):
                        r=old['roi_models'][j]
                        b=direct_beta(p,r['nuisance_penalty'],r['stimulus_penalty'],r['stimulus_penalty'])
                        reproduced[:,j]=predict_prepared(p,b)[:,j]
                        r=al['roi_models'][j]
                        b=direct_beta(p,r['nuisance_penalty'],r['stimulus_penalty'],np.inf)
                        off_prediction[:,j]=predict_prepared(p,b)[:,j]
                    original_diff=float(np.max(np.abs(reproduced-old['reference_prediction'])))
                    baseline_diff=float(np.max(np.abs(off_prediction-al['reference_prediction'])))
                    assert np.allclose(reproduced,old['reference_prediction'],rtol=1e-7,atol=1e-6)
                    assert np.allclose(off_prediction,al['reference_prediction'],rtol=1e-7,atol=1e-6)
                    full=np.empty_like(Y[te]);fits=[]
                    for j,roi in enumerate(ROIS):
                        c,a,e=CANDIDATES[best[j]]
                        b=direct_beta(p,c,a,e)
                        full[:,j]=predict_prepared(p,b)[:,j]
                        fits.append(dict(roi=roi,beta=b[:,j],nuisance_penalty=c,control_penalty=a,embedding_penalty=e,embedding_excluded=bool(np.isinf(e))))
                        if np.isinf(e):assert np.all(b[101:]==0)
                    f={k:p[k] for k in ['pca','confound_scaler','stimulus_scaler','zmean','ymean','ysd']}
                    f.update(model=model,scheme='separate',subject=subject,fold=fold,roi_names=np.array(ROIS),roi_models=fits,
                        train_frames=tr,test_frames=te,delays=DELAYS,reference_prediction=full,design_sha256=design_hash,
                        inner_selection_records=records,original_reference_reproduction_error=original_diff,off_baseline_reproduction_error=baseline_diff)
                    joblib.dump(f,target)
                    np.savez_compressed(dest/f'{subject}_fold-{fold}_validation.npz',candidates=CANDIDATES,pooled_inner_sse=losses,selected_indices=best)
                for fit in f['roi_models']:
                    parameters.append({k:v for k,v in fit.items() if k!='beta'}|dict(model=model,subject=subject,fold=fold))
                inner_records.extend(records)
                checks.append(dict(model=model,subject=subject,fold=fold,original_reference_difference=original_diff,off_baseline_difference=baseline_diff))
                sse+=np.square(Y[te]-full).sum(axis=0);den+=np.square(Y[te]-Y[tr].mean(axis=0)).sum(axis=0)
                all_y.append(Y[te]);all_pred.append(full);frames.append(te);folds.append(np.full(len(te),fold))
                print(f'{model} {subject} fold {fold}/5 complete; elapsed {time.monotonic()-start:.1f}s',flush=True)
            actual=np.concatenate(all_y);prediction=np.concatenate(all_pred)
            np.savez_compressed(reference/f'{model}_{subject}_predictions.npz',actual=actual,reference=prediction,frame=np.concatenate(frames),fold=np.concatenate(folds),denominator=den,roi_names=np.array(ROIS))
            for j,roi in enumerate(ROIS):
                rows.append(dict(scheme='separate',model=model,subject=subject,roi=roi,r2=1-sse[j]/den[j],pearson_r=float(np.corrcoef(actual[:,j],prediction[:,j])[0,1]),n_test=len(actual)))
            pd.DataFrame(rows).to_csv(reference/'scores.csv',index=False)
            pd.DataFrame(parameters).to_csv(reference/'parameters.csv',index=False)
            pd.DataFrame(checks).to_csv(reference/'reproduction_checks.csv',index=False)
            pd.DataFrame(inner_records).to_csv(reference/'inner_validation_comparison.csv',index=False)
    assert len(rows)==252 and len(parameters)==1260 and len(checks)==315
    print('\nSeparate reference training complete.\n',pd.DataFrame(rows).groupby(['model','roi']).r2.agg(['mean','median']).round(6).to_string(),flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1):run()
