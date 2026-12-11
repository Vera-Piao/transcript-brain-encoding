"""Frozen embedding-path diagnostics. No training, LM inference or downloads.

Interventions are specified in design.json before any diagnostic predictions.
They do not simulate a transcription error rate and do not measure human effects.
"""
from pathlib import Path
import hashlib
import json
import time
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parent
M2=PROJECT/'preprocessing'
M3=PROJECT/'reference'
Q=PROJECT/'qwen'
OUT=ROOT/'outputs'
OUT.mkdir(exist_ok=True)
ROIS=['left_pMTG','left_AG','left_Heschl','right_Heschl']
N_SEEDS=50
DESIGN={
    'status':'Post-main-study exploratory diagnostic, defined before diagnostic evaluation',
    'models':['G','T','Q'], 'n_participants':21, 'rois':ROIS,
    'conditions':{
        'embedding_ablation':'Set centered standardized embedding columns to zero. Preserve every other feature, intercept and coefficient. Not a refitted AL model.',
        'embedding_time_permutation':'Permute reduced TR vectors among the unique held-out source TRs, then build the four lags with one coherent source mapping per fold. No training-source vectors imported.'},
    'permutation_seeds':list(range(N_SEEDS)),
    'permutation_rng_rule':'SeedSequence([20261213, seed, numeric_subject, fold]); shared across representation models',
    'inference':'Seed-average each participant, 24 two-sided mean-loss contrasts (3 models x 4 ROIs x 2 interventions). 99,999 shared participant sign flips. Holm across 24. Additionally report pooled 226-test adjustment with the 190 main and 12 Qwen tests.',
    'bootstrap':'20,000 participant percentile bootstrap resamples, pointwise 95% intervals',
    'test_seed':20261214, 'bootstrap_seed':20261215,
    'primary_metric':'Loss = reference pooled predictive R2 - diagnostic R2, denominators use training-fold means',
    'additional_metrics':['Prediction-shift RMSE in original ROI signal units','sqrt(sum prediction shift squared / pooled training-mean denominator)'],
    'exclusions':'None. All 21 participants retained, including previously identified failures.',
    'interpretation':'Tests reliance on embedding pathway and alignment sensitivity of frozen predictors. Not a physiological intervention, not an ASR substitution experiment, no failure-threshold or general-robustness claim.'
}

def holm(p):
    p=np.asarray(p,dtype=float)
    order=np.argsort(p)
    out=np.empty_like(p)
    out[order]=np.minimum(1,np.maximum.accumulate((len(p)-np.arange(len(p)))*p[order]))
    return out

def run():
    # Immutable settings for this run are saved before reading diagnostic results.
    design_path=OUT/'design.json'
    if design_path.exists():
        assert json.loads(design_path.read_text())==DESIGN,'Existing design differs.'
    else:
        design_path.write_text(json.dumps(DESIGN,indent=2))
    start=time.monotonic()
    base=np.column_stack([np.load(M2/'data/processed/acoustic_design.npz')['X'],
                          np.load(M2/'data/processed/lexical_design.npz')['X']])
    assert base.shape==(1040,52)
    paths={'G':M2/'data/processed/glove_reference.npz',
           'T':M2/'data/processed/gpt2_reference.npz',
           'Q':Q/'data/processed/qwen_reference.npz'}
    reference_scores=pd.read_csv(Q/'outputs/reference/all_reference_scores.csv').set_index(['model','subject','roi'])
    inputs=sorted((M2/'data/processed').glob('sub-*_model_inputs.npz'))
    assert len(inputs)==21
    rows,checks,permutation_checks=[],[],[]
    archive=OUT/'predictions'
    archive.mkdir(exist_ok=True)
    provenance={'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'design_sha256':hashlib.sha256(design_path.read_bytes()).hexdigest(),
                'input_sha256':{str(p.relative_to(PROJECT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths.values()}}
    (OUT/'provenance.json').write_text(json.dumps(provenance,indent=2))
    for model in DESIGN['models']:
        E=np.load(paths[model])['tr_vectors']
        model_root=Q if model=='Q' else M3
        for k,path in enumerate(inputs,1):
            subject=path.name.split('_')[0]
            inp=np.load(path)
            Y,C=inp['Y'],inp['C']
            assert list(inp['roi_names'])==ROIS
            denom=np.zeros(4)
            actual_parts=[];ref_parts=[];ablation_parts=[];permuted_parts=[];frame_parts=[];fold_parts=[]
            for fold in range(1,6):
                frozen_path=model_root/f'models/reference/{model}/{subject}_fold-{fold}.joblib'
                f=joblib.load(frozen_path)
                split=np.load(M3/f'splits/{subject}_fold-{fold}.npz')
                tr,te=f['train_frames'],f['test_frames']
                assert np.array_equal(tr,split['train']) and np.array_equal(te,split['test'])
                assert list(f['roi_names'])==ROIS
                reduced=f['pca'].transform(E)
                nc=C.shape[1]
                assert nc==49
                emb_start=nc+base.shape[1]
                def design_matrix(lagged):
                    # Cast lagged features exactly as in the final training implementation.
                    X=np.column_stack([base[te],np.asarray(lagged,dtype=np.float64)])
                    return np.column_stack([f['confound_scaler'].transform(C[te]),f['stimulus_scaler'].transform(X)])-f['zmean']
                beta=np.column_stack([r['beta'] for r in f['roi_models']])
                def prediction(Z):
                    ans=(Z @ beta)*f['ysd']+f['ymean']
                    assert np.isfinite(ans).all()
                    return ans
                Z=design_matrix(np.column_stack([reduced[te-d] for d in f['delays']]))
                reference=prediction(Z)
                error=np.max(np.abs(reference-f['reference_prediction']))
                assert np.allclose(reference,f['reference_prediction'],rtol=1e-7,atol=1e-7)
                checks.append(dict(model=model,subject=subject,fold=fold,max_reference_error=float(error)))
                ablated=Z.copy();ablated[:,emb_start:]=0
                assert np.array_equal(ablated[:,:emb_start],Z[:,:emb_start])
                ablation=prediction(ablated)
                assert np.allclose(reference-ablation,(Z[:,emb_start:] @ beta[emb_start:])*f['ysd'],rtol=1e-6,atol=1e-6)
                source=np.unique(np.concatenate([te-d for d in f['delays']]))
                train_source=np.unique(np.concatenate([tr-d for d in f['delays']]))
                assert not np.intersect1d(source,train_source).size
                indices=[np.searchsorted(source,te-d) for d in f['delays']]
                permuted=[];mappings=[]
                for seed in range(N_SEEDS):
                    rng=np.random.default_rng(np.random.SeedSequence([20261213,seed,int(subject[4:]),fold]))
                    order=rng.permutation(len(source))
                    shuffled=reduced[source[order]]
                    lagged=np.column_stack([shuffled[i] for i in indices])
                    changed=design_matrix(lagged)
                    assert np.array_equal(changed[:,:emb_start],Z[:,:emb_start])
                    permuted.append(prediction(changed))
                    mappings.append(source[order])
                    permutation_checks.append(dict(model=model,subject=subject,fold=fold,seed=seed,
                        n_source=len(source),fraction_moved=float(np.mean(order!=np.arange(len(source)))),training_source_overlap=0))
                np.savez_compressed(archive/f'{model}_{subject}_fold-{fold}_source_maps.npz',source=source,mapped_source=np.stack(mappings))
                actual_parts.append(Y[te]);ref_parts.append(reference);ablation_parts.append(ablation);permuted_parts.append(np.stack(permuted))
                frame_parts.append(te);fold_parts.append(np.full(len(te),fold))
                denom+=np.sum((Y[te]-Y[tr].mean(axis=0))**2,axis=0)
            actual=np.concatenate(actual_parts)
            ref=np.concatenate(ref_parts)
            ablation=np.concatenate(ablation_parts)
            perms=np.concatenate(permuted_parts,axis=1)
            sse_ref=np.sum((actual-ref)**2,axis=0)
            ref_r2=1-sse_ref/denom
            assert np.allclose(ref_r2,[reference_scores.loc[(model,subject,r),'r2'] for r in ROIS],atol=1e-7,rtol=1e-7)
            interventions=[('embedding_ablation',-1,ablation)]+[('embedding_time_permutation',seed,perms[seed]) for seed in range(N_SEEDS)]
            for condition,seed,pred in interventions:
                sse=np.sum((actual-pred)**2,axis=0)
                r2=1-sse/denom
                shift_sse=np.sum((pred-ref)**2,axis=0)
                # Exact squared-error decomposition validates loss direction and scale.
                decomposed=(shift_sse-2*np.sum((actual-ref)*(pred-ref),axis=0))/denom
                assert np.allclose(ref_r2-r2,decomposed,rtol=1e-6,atol=1e-9)
                for j,roi in enumerate(ROIS):
                    rows.append(dict(model=model,subject=subject,roi=roi,condition=condition,seed=seed,
                        reference_r2=ref_r2[j],diagnostic_r2=r2[j],paired_loss=ref_r2[j]-r2[j],
                        prediction_shift_rmse=np.sqrt(shift_sse[j]/len(actual)),normalized_shift=np.sqrt(shift_sse[j]/denom[j]),
                        n_test=len(actual),denominator=denom[j]))
            np.savez_compressed(archive/f'{model}_{subject}_predictions.npz',
                frame=np.concatenate(frame_parts),fold=np.concatenate(fold_parts),roi_names=np.array(ROIS),
                actual=actual,reference=ref,embedding_ablation=ablation,embedding_time_permutation=perms)
            pd.DataFrame(rows).to_csv(OUT/'scores.csv',index=False)
            print(f'{model} {k}/21 {subject}: complete, elapsed {time.monotonic()-start:.1f}s',flush=True)
    scores=pd.DataFrame(rows)
    assert len(scores)==3*21*4*51
    participant=scores.groupby(['model','subject','roi','condition'],as_index=False)[
        ['reference_r2','diagnostic_r2','paired_loss','prediction_shift_rmse','normalized_shift','n_test']].mean()
    participant.to_csv(OUT/'participant_seed_means.csv',index=False)
    pd.DataFrame(checks).to_csv(OUT/'reference_reproduction_checks.csv',index=False)
    pd.DataFrame(permutation_checks).to_csv(OUT/'permutation_checks.csv',index=False)
    inference(participant)
    print('Completed. No refitting, participant exclusions, layer selection, or model downloads.',flush=True)

def inference(participant):
    labels=[];vectors=[]
    subjects=sorted(participant.subject.unique())
    for (model,roi,condition),g in participant.groupby(['model','roi','condition']):
        g=g.set_index('subject').reindex(subjects)
        assert len(g)==21 and g.paired_loss.notna().all()
        vectors.append(g.paired_loss.to_numpy())
        labels.append(dict(model=model,roi=roi,condition=condition,n=21,
            median_reference_r2=g.reference_r2.median(),median_diagnostic_r2=g.diagnostic_r2.median(),
            median_loss=g.paired_loss.median(),positive_loss_count=int((g.paired_loss>0).sum()),
            mean_prediction_shift_rmse=g.prediction_shift_rmse.mean(),mean_normalized_shift=g.normalized_shift.mean()))
    X=np.column_stack(vectors)
    assert X.shape==(21,24)
    observed=X.mean(axis=0)
    rng=np.random.default_rng(DESIGN['test_seed']);count=np.zeros(24,int);n=99999
    for start in range(0,n,5000):
        signs=rng.choice([-1.,1.],size=(min(5000,n-start),21))
        count+=(np.abs(signs @ X/21)>=np.abs(observed)[None]-1e-15).sum(axis=0)
    rng=np.random.default_rng(DESIGN['bootstrap_seed'])
    resampled=rng.integers(0,21,size=(20000,21))
    boot=X[resampled].mean(axis=1)
    table=pd.DataFrame(labels)
    table['mean_loss']=observed
    table['ci_low'],table['ci_high']=np.quantile(boot,[.025,.975],axis=0)
    table['p_signflip']=(count+1)/(n+1)
    table['p_holm_24']=holm(table.p_signflip)
    old_main=pd.read_csv(M3/'outputs/final_inference/all_contrasts.csv').p_signflip.to_numpy()
    old_q=pd.read_csv(Q/'outputs/reference/qwen_paired_inference.csv').p_signflip.to_numpy()
    assert len(old_main)==190 and len(old_q)==12
    all_p=np.concatenate([old_main,old_q,table.p_signflip.to_numpy()])
    table['p_holm_pooled_226']=holm(all_p)[-24:]
    table.to_csv(OUT/'inference.csv',index=False)
    print('\n=== Diagnostic mean losses (positive = worse) ===',flush=True)
    print(table[['model','roi','condition','mean_loss','median_loss','ci_low','ci_high','positive_loss_count','p_holm_24','p_holm_pooled_226']].round(6).to_string(index=False),flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1):
        run()
