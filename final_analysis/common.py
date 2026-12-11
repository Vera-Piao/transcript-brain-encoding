from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from scipy.linalg import cho_factor, cho_solve, eigh

ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parent
M2=PROJECT/'preprocessing';M3=PROJECT/'reference';Q=PROJECT/'qwen'
OUT=ROOT/'outputs';OUT.mkdir(exist_ok=True)
GRID=np.array([1.,10.,100.,1000.,1e4,1e5,1e6])
DELAYS=[2,3,4,5]
ROIS=['left_pMTG','left_AG','left_Heschl','right_Heschl']
CANDIDATES=np.array([(c,a,e) for c in GRID for a in GRID for e in [np.inf,*GRID]])
_BASE = None

def load_base():
    """Load the shared acoustic/lexical design only for model evaluation.

    Score-table reconstruction requires no raw neural data or model weights.
    """
    global _BASE
    if _BASE is None:
        acoustic = np.load(M2 / 'data/processed/acoustic_design.npz')['X']
        lexical = np.load(M2 / 'data/processed/lexical_design.npz')['X']
        _BASE = np.column_stack([acoustic, lexical])
        assert _BASE.shape == (1040, 52)
    return _BASE

def embeddings(model):
    paths={'G':M2/'data/processed/glove_reference.npz','T':M2/'data/processed/gpt2_reference.npz','Q':Q/'data/processed/qwen_reference.npz'}
    return np.load(paths[model])['tr_vectors']

def prepare(E,train,test,C,Y):
    """Fit PCA and scaling on training rows only, then transform held-out rows."""
    source=np.unique(np.concatenate([train-d for d in DELAYS]))
    pca=PCA(n_components=32,svd_solver='randomized',random_state=0).fit(E[source])
    reduced=pca.transform(E)
    lagged=np.full((len(E),128),np.nan)
    for j,d in enumerate(DELAYS):lagged[d:,j*32:(j+1)*32]=reduced[:-d]
    X=np.column_stack([load_base(),lagged])
    cs=StandardScaler().fit(C[train]);xs=StandardScaler().fit(X[train])
    Z=np.column_stack([cs.transform(C[train]),xs.transform(X[train])])
    zmean=Z.mean(axis=0);Z-=zmean
    Ztest=np.column_stack([cs.transform(C[test]),xs.transform(X[test])])-zmean
    ymean=Y[train].mean(axis=0);ysd=Y[train].std(axis=0)
    assert np.all(ysd>1e-8) and np.isfinite(Z).all() and np.isfinite(Ztest).all()
    yn=(Y[train]-ymean)/ysd
    return dict(gram=Z.T@Z,rhs=Z.T@yn,ztest=Ztest,zmean=zmean,ymean=ymean,ysd=ysd,
        pca=pca,confound_scaler=cs,stimulus_scaler=xs)

def direct_beta(p,c,a,e):
    """Solve the penalized system; infinite embedding penalty means exclusion."""
    width=101 if np.isinf(e) else 229
    A=p['gram'][:width,:width].copy()
    penalties=np.r_[np.full(49,c),np.full(52,a),np.full(128,e)] if width==229 else np.r_[np.full(49,c),np.full(52,a)]
    A[np.diag_indices(width)]+=penalties
    beta=np.zeros((229,4))
    beta[:width]=cho_solve(cho_factor(A,lower=True,check_finite=False),p['rhs'][:width],check_finite=False)
    return beta

def predict_prepared(p,beta):
    return (p['ztest']@beta)*p['ysd']+p['ymean']

def validation_losses(p,Ytest,check_solver=False):
    """Exact block elimination, eigensolve over embedding penalties; validated against Cholesky."""
    G,R=p['gram'],p['rhs'];H=G[:101,101:];EE=G[101:,101:]
    result=[]
    for c in GRID:
        for a in GRID:
            A=G[:101,:101].copy()
            A[np.diag_indices(101)]+=np.r_[np.full(49,c),np.full(52,a)]
            factor=cho_factor(A,lower=True,check_finite=False)
            a0=cho_solve(factor,R[:101],check_finite=False)
            invH=cho_solve(factor,H,check_finite=False)
            S=EE-H.T@invH;S=(S+S.T)/2
            eig,U=eigh(S,check_finite=False)
            assert eig.min()>-1e-5
            eig=np.maximum(eig,0)
            transformed=U.T@(R[101:]-H.T@a0)
            bE=np.zeros((128,8,4))
            for k,e in enumerate(GRID,1):bE[:,k]=U@(transformed/(eig+e)[:,None])
            bA=a0[:,None,:]-np.einsum('ij,jkr->ikr',invH,bE)
            betas=np.concatenate([bA,bE],axis=0)
            prediction=(p['ztest']@betas.reshape(229,32)).reshape(len(Ytest),8,4)*p['ysd']+p['ymean']
            assert np.isfinite(prediction).all()
            result.extend(np.square(Ytest[:,None,:]-prediction).sum(axis=0))
            if check_solver and (c,a) in [(1.,1.),(100.,1000.),(1e6,1e6)]:
                for k,e in [(0,np.inf),(1,1.),(4,1000.),(7,1e6)]:
                    beta=direct_beta(p,c,a,e)
                    pred=predict_prepared(p,beta)
                    assert np.allclose(pred,prediction[:,k],rtol=1e-7,atol=1e-6),f'Schur/Cholesky mismatch {c,a,e}'
    result=np.asarray(result)
    assert result.shape==(392,4)
    return result

def evaluate_frozen(f,C,E,L,test=None):
    """Apply stored transformations and coefficients without estimating parameters."""
    te=f['test_frames'] if test is None else test
    A=load_base()[:,:36]
    X=np.column_stack([A[te],L[te]])
    if E is not None:
        reduced=f['pca'].transform(E)
        lagged=np.column_stack([reduced[te-d] for d in f['delays']]).astype(float)
        X=np.column_stack([X,lagged])
    Z=np.column_stack([f['confound_scaler'].transform(C[te]),f['stimulus_scaler'].transform(X)])-f['zmean']
    beta=np.column_stack([r['beta'] for r in f['roi_models']])
    pred=(Z@beta)*f['ysd']+f['ymean']
    assert np.isfinite(pred).all()
    return pred

def condition_paths():
    paths=[]
    for rate in ['05pct','15pct']:
        paths.extend(M3/f'outputs/formal_corruptions/random_{rate}_seed{s}' for s in range(5))
    for rate in ['30pct','50pct','75pct','maxpct']:
        paths.extend(PROJECT/f'high_error/outputs/corruptions/random_{rate}_seed{s}' for s in range(5))
    assert len(paths)==30 and all((p/'manifest.json').is_file() for p in paths)
    return paths
