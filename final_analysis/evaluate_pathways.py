"""Frozen matched-baseline factorial pathway evaluation under both regularizers."""
import hashlib,json,time
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from common import ROOT,M2,M3,Q,OUT,load_base,ROIS,embeddings,evaluate_frozen,condition_paths

def run():
    BASE = load_base()
    out=OUT/'pathways';out.mkdir(exist_ok=True)
    folders=condition_paths()
    manifests=[json.loads((p/'manifest.json').read_text()) for p in folders]
    labels=[m['condition'] for m in manifests]
    Lclean=BASE[:,36:]
    Lnoise=[np.load(ROOT/f"data/lexical/{c}.npz")['X'] for c in labels]
    inputs=sorted((M2/'data/processed').glob('sub-*_model_inputs.npz'))
    baseline={};baseline_rows=[];checks=[]
    start=time.monotonic()
    for path in inputs:
        subject=path.name.split('_')[0];inp=np.load(path);Y,C=inp['Y'],inp['C']
        denom=np.zeros(4);ys=[];clean=[];noisy=[];frames=[];folds=[]
        for fold in range(1,6):
            f=joblib.load(M3/f'models/reference/AL/{subject}_fold-{fold}.joblib');tr,te=f['train_frames'],f['test_frames']
            ref=evaluate_frozen(f,C,None,Lclean)
            assert np.allclose(ref,f['reference_prediction'],rtol=1e-7,atol=1e-6)
            pred=np.stack([evaluate_frozen(f,C,None,L) for L in Lnoise])
            ys.append(Y[te]);clean.append(ref);noisy.append(pred);frames.append(te);folds.append(np.full(len(te),fold))
            denom+=np.square(Y[te]-Y[tr].mean(axis=0)).sum(axis=0)
        actual=np.concatenate(ys);ref=np.concatenate(clean);pert=np.concatenate(noisy,axis=1)
        r2clean=1-np.square(actual-ref).sum(axis=0)/denom
        r2noisy=1-np.square(actual[None]-pert).sum(axis=1)/denom
        baseline[subject]=(r2clean,r2noisy,actual,np.concatenate(frames),np.concatenate(folds),denom)
        np.savez_compressed(out/f'AL_{subject}_predictions.npz',conditions=np.array(labels),actual=actual,reference=ref,lexical_only=pert,frame=np.concatenate(frames),fold=np.concatenate(folds),denominator=denom,roi_names=np.array(ROIS))
        for c,m in enumerate(manifests):
            for j,roi in enumerate(ROIS):baseline_rows.append(dict(subject=subject,roi=roi,condition=m['condition'],seed=m['seed'],rate=m['requested_rate'],reference_r2=r2clean[j],noisy_r2=r2noisy[c,j],paired_loss=r2clean[j]-r2noisy[c,j]))
    pd.DataFrame(baseline_rows).to_csv(out/'baseline_scores.csv',index=False)
    rows=[];reference_rows=[]
    for model,name in [('G','glove'),('T','gpt2')]:
        Eclean=embeddings(model)
        Enoise=[]
        for folder in folders:
            meta=json.loads((folder/'embedding_metadata.json').read_text())
            assert meta['manifest_sha256']==hashlib.sha256((folder/'manifest.json').read_bytes()).hexdigest()
            Enoise.append(np.load(folder/f'{name}_perturbed.npz')['tr_vectors'])
        for scheme in ['shared','separate']:
            modeldir=M3/f'models/reference/{model}' if scheme=='shared' else ROOT/f'models/separate/{model}'
            for k,path in enumerate(inputs,1):
                subject=path.name.split('_')[0];inp=np.load(path);Y,C=inp['Y'],inp['C']
                all_ref=[];all_e=[];all_l=[];all_joint=[];frame_parts=[];fold_parts=[]
                for fold in range(1,6):
                    f=joblib.load(modeldir/f'{subject}_fold-{fold}.joblib');te=f['test_frames']
                    ref=evaluate_frozen(f,C,Eclean,Lclean)
                    refdiff=float(np.max(np.abs(ref-f['reference_prediction'])))
                    assert np.allclose(ref,f['reference_prediction'],rtol=1e-7,atol=1e-6)
                    ep=np.stack([evaluate_frozen(f,C,E,Lclean) for E in Enoise])
                    lp=np.stack([evaluate_frozen(f,C,Eclean,L) for L in Lnoise])
                    # For frozen linear encoders with componentwise scalers this identity is exact, apart from floating arithmetic.
                    joint=ep+lp-ref[None]
                    joint_direct_error=0.
                    for c in [0,15,29]:
                        direct=evaluate_frozen(f,C,Enoise[c],Lnoise[c])
                        joint_direct_error=max(joint_direct_error,float(np.max(np.abs(direct-joint[c]))))
                        assert np.allclose(direct,joint[c],rtol=1e-7,atol=1e-6)
                    checks.append(dict(scheme=scheme,model=model,subject=subject,fold=fold,reference_difference=refdiff,joint_direct_difference=joint_direct_error))
                    all_ref.append(ref);all_e.append(ep);all_l.append(lp);all_joint.append(joint);frame_parts.append(te);fold_parts.append(np.full(len(te),fold))
                ref=np.concatenate(all_ref);ep=np.concatenate(all_e,axis=1);lp=np.concatenate(all_l,axis=1);jp=np.concatenate(all_joint,axis=1)
                alclean,alnoisy,actual,frames,folds,denom=baseline[subject]
                assert np.array_equal(frames,np.concatenate(frame_parts)) and np.array_equal(folds,np.concatenate(fold_parts))
                r2ref=1-np.square(actual-ref).sum(axis=0)/denom
                sse_ref=np.square(actual-ref).sum(axis=0)
                for j,roi in enumerate(ROIS):reference_rows.append(dict(scheme=scheme,model=model,subject=subject,roi=roi,r2=r2ref[j],baseline_r2=alclean[j],gain=r2ref[j]-alclean[j]))
                for pathway,pred in [('embedding_only',ep),('lexical_only',lp),('joint',jp)]:
                    sse=np.square(actual[None]-pred).sum(axis=1)
                    r2=1-sse/denom
                    matched=np.broadcast_to(alclean,r2.shape) if pathway=='embedding_only' else alnoisy
                    gain=r2-matched;clean_gain=r2ref-alclean
                    for c,m in enumerate(manifests):
                        for j,roi in enumerate(ROIS):
                            rows.append(dict(scheme=scheme,model=model,subject=subject,roi=roi,pathway=pathway,condition=m['condition'],seed=m['seed'],rate=m['requested_rate'],actual_eligible_rate=m['actual_eligible_rate'],timed_word_rate=m['timed_word_rate'],
                                reference_r2=r2ref[j],perturbed_r2=r2[c,j],paired_loss=r2ref[j]-r2[c,j],matched_baseline_r2=matched[c,j],clean_baseline_r2=alclean[j],
                                clean_gain=clean_gain[j],perturbed_gain=gain[c,j],change_in_gain=gain[c,j]-clean_gain[j],relative_mse_increase=sse[c,j]/sse_ref[j]-1,
                                prediction_shift_rmse=float(np.sqrt(np.mean((pred[c,:,j]-ref[:,j])**2))),n_test=len(actual)))
                np.savez_compressed(out/f'{scheme}_{model}_{subject}_predictions.npz',conditions=np.array(labels),actual=actual,reference=ref,embedding_only=ep,lexical_only=lp,joint=jp,
                    frame=frames,fold=folds,denominator=denom,roi_names=np.array(ROIS))
                pd.DataFrame(rows).to_csv(out/'scores.csv',index=False)
                print(f'{scheme} {model} {k}/21 {subject} pathways scored; elapsed {time.monotonic()-start:.1f}s',flush=True)
    assert len(rows)==2*2*21*4*30*3
    pd.DataFrame(checks).to_csv(out/'reproduction_checks.csv',index=False)
    pd.DataFrame(reference_rows).to_csv(out/'reference_scores.csv',index=False)
    part=pd.DataFrame(rows).groupby(['scheme','model','subject','roi','pathway','rate'],as_index=False)[
        ['actual_eligible_rate','timed_word_rate','reference_r2','perturbed_r2','paired_loss','matched_baseline_r2','clean_baseline_r2','clean_gain','perturbed_gain','change_in_gain','relative_mse_increase','prediction_shift_rmse']].mean()
    part.to_csv(out/'participant_seed_means.csv',index=False)
    print('All pathway conditions complete. No corrupted-input refitting.',flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1):run()
