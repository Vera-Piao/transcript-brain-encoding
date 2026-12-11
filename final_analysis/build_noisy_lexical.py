"""Recompute text-derived lexical statistics for the exact existing substitutions."""
from functools import lru_cache
import hashlib,json,unicodedata
import numpy as np
import pandas as pd
from wordfreq import zipf_frequency
from importlib.metadata import version
from common import ROOT,M2,OUT,DELAYS,condition_paths

def normalize(word):return unicodedata.normalize('NFKC',word).replace('’',"'").lower()
@lru_cache(None)
def frequency(word):return zipf_frequency(word,'en')

def run():
    assert version('wordfreq')=='3.1.1'
    words=json.loads((M2/'narratives_catalog/stimuli/gentle/tunnel/align.json').read_text())['words']
    clean=pd.read_csv(M2/'data/processed/lexical_features.csv')
    names=['word_onset_count','phoneme_onset_count','mean_word_length','mean_zipf_frequency']
    clean_features=clean[names].to_numpy()
    frames=np.full(len(words),-1,dtype=int);phone_counts=np.zeros(1040)
    for i,w in enumerate(words):
        start,end=w.get('start'),w.get('end')
        if start is None or end is None or not np.isfinite(start) or not np.isfinite(end) or start<0 or end<=start:continue
        frames[i]=int(np.floor((start+3.)/1.5))
        elapsed=0.
        for phone in w.get('phones',[]):
            d=float(phone['duration']);assert np.isfinite(d) and d>=0
            name=phone['phone'].split('_')[0].lower();frame=int(np.floor((start+elapsed+3.)/1.5))
            if name not in {'sil','sp','spn','<unk>'} and 0<=frame<1040:phone_counts[frame]+=1
            elapsed+=d
    assert np.array_equal(frames,np.load(M2/'data/processed/glove_reference.npz')['word_frames'])
    def features(sequence):
        count=np.zeros(1040);length=np.zeros(1040);freq=np.zeros(1040)
        for i in np.flatnonzero(frames>=0):
            w=normalize(sequence[i]);f=frames[i]
            count[f]+=1;length[f]+=sum(c.isalpha() for c in w);freq[f]+=frequency(w)
        return np.column_stack([count,phone_counts,np.divide(length,count,out=np.zeros(1040),where=count>0),np.divide(freq,count,out=np.zeros(1040),where=count>0)])
    def delayed(f):
        x=np.full((1040,16),np.nan)
        for j,d in enumerate(DELAYS):x[d:,4*j:4*(j+1)]=f[:-d]
        return x
    reference=features([w['word'] for w in words])
    refX=np.load(M2/'data/processed/lexical_design.npz')['X']
    assert np.allclose(reference,clean_features,atol=1e-12,rtol=0)
    assert np.allclose(delayed(reference),refX,atol=1e-12,rtol=0,equal_nan=True)
    dest=ROOT/'data/lexical';dest.mkdir(parents=True,exist_ok=True)
    rows=[]
    for folder in condition_paths():
        manifest_path=folder/'manifest.json';m=json.loads(manifest_path.read_text())
        f=features(m['word_sequence']);X=delayed(f)
        assert np.array_equal(f[:,:2],reference[:,:2])
        assert np.array_equal(np.isfinite(X),np.isfinite(refX))
        assert np.isfinite(f).all()
        row=dict(condition=m['condition'],seed=m['seed'],requested_rate=m['requested_rate'],actual_eligible_rate=m['actual_eligible_rate'],substitutions=m['substitutions'],timed_word_rate=m['timed_word_rate'],
            manifest_path=str(manifest_path),manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
            changed_length_TRs=int(np.sum(f[:,2]!=reference[:,2])),changed_frequency_TRs=int(np.sum(f[:,3]!=reference[:,3])),
            rms_length_change=float(np.sqrt(np.mean((f[:,2]-reference[:,2])**2))),rms_frequency_change=float(np.sqrt(np.mean((f[:,3]-reference[:,3])**2))))
        np.savez_compressed(dest/f"{m['condition']}.npz",X=X,features=f,feature_names=np.array(names),word_frames=frames)
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT/'lexical_conditions.csv',index=False)
    meta=dict(reference_reproduction_passed=True,wordfreq_version=version('wordfreq'),word_and_phoneme_counts_fixed=True,n_conditions=30,
        design_sha256=hashlib.sha256((ROOT/'design.json').read_bytes()).hexdigest(),script_sha256=hashlib.sha256(__import__('pathlib').Path(__file__).read_bytes()).hexdigest())
    (OUT/'lexical_metadata.json').write_text(json.dumps(meta,indent=2))
    print(pd.DataFrame(rows).groupby('requested_rate')[['changed_length_TRs','changed_frequency_TRs','rms_length_change','rms_frequency_change']].mean().round(6).to_string())
    print('Reproduced clean lexical features and saved 30 noisy conditions. Counts and alignment unchanged.')

if __name__=='__main__':run()
