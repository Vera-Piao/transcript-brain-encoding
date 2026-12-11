"""Extend original random transcripts while retaining existing 15% changes exactly."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
import spacy
from transformers import AutoTokenizer

ROOT=Path(__file__).resolve().parent
M2=ROOT.parent/'preprocessing'
M3=ROOT.parent/'reference'
OUT=ROOT/'outputs/corruptions'
OUT.mkdir(parents=True,exist_ok=True)
design=json.loads((ROOT/'design.json').read_text())
candidates=json.loads((M3/'outputs/corruption_design/replacement_candidates.json').read_text())
table=pd.read_csv(M3/'outputs/corruption_design/word_candidate_summary.csv').set_index('word_index')
reference=json.loads((M2/'narratives_catalog/stimuli/gentle/tunnel/align.json').read_text())
words,text=reference['words'],reference['transcript']
meta=json.loads((M2/'outputs/gpt2_extraction_metadata.json').read_text())
tokenizer=AutoTokenizer.from_pretrained(meta['model'],revision=meta['revision'],cache_dir=str(M2/'models/gpt2'),local_files_only=True,use_fast=True)
nlp=spacy.load('en_core_web_sm')
assert spacy.__version__==candidates['spacy_version'] and nlp.meta['version']==candidates['spacy_model_version']
eligible=np.array(sorted(map(int,candidates['candidates'])))
assert len(eligible)==2912
spans=[(w['startOffset'],w['endOffset']) for w in words]
def encode(document,spans):
    enc=tokenizer(document,add_special_tokens=False,return_offsets_mapping=True)
    ids=np.asarray(enc['input_ids']);offsets=np.asarray(enc['offset_mapping'])
    first=[];last=[];counts=[]
    for start,end in spans:
        positions=np.flatnonzero((offsets[:,0]<end)&(offsets[:,1]>start))
        assert len(positions) and offsets[positions[-1],1]<=end
        first.append(positions[0]);last.append(positions[-1]);counts.append(len(positions))
    return ids,np.array(first),np.array(last),np.array(counts)
old_ids,old_first,old_last,old_counts=encode(text,spans)
reference_hash=hashlib.sha256(text.encode()).hexdigest()
assert reference_hash==meta['transcript_sha256']==candidates['reference_sha256']
cache={}
def compatible(i,replacement):
    key=(i,replacement)
    if key in cache:return cache[key]
    start,end=spans[i]
    enc=tokenizer(text[:start]+replacement+text[end:],add_special_tokens=False,return_offsets_mapping=True)
    ids=np.asarray(enc['input_ids']);off=np.asarray(enc['offset_mapping'])
    pos=np.flatnonzero((off[:,0]<start+len(replacement))&(off[:,1]>start))
    left,right=old_first[i],old_last[i]+1
    passed=len(ids)==len(old_ids) and np.array_equal(pos,np.arange(left,right)) and np.array_equal(ids[:left],old_ids[:left]) and np.array_equal(ids[right:],old_ids[right:])
    cache[key]=bool(passed)
    return bool(passed)

def reconstruct(sequence):
    chunks=[];new_spans=[];cursor=0;length=0
    for i,w in enumerate(words):
        start,end=spans[i]
        assert text[start:end]==w['word']
        gap=text[cursor:start];chunks.extend([gap,sequence[i]])
        length+=len(gap);new_spans.append((length,length+len(sequence[i])))
        length+=len(sequence[i]);cursor=end
    chunks.append(text[cursor:])
    return ''.join(chunks),new_spans

summary=[];feasibility=[]
for seed in range(5):
    original=json.loads((M3/f'outputs/formal_corruptions/random_15pct_seed{seed}/manifest.json').read_text())
    rng_order=np.random.default_rng(np.random.SeedSequence([20261204,seed,0]))
    order=rng_order.permutation(eligible)
    old_changed=set(original['changed_indices'])
    assert set(order[:436])==old_changed
    replacements={i:original['word_sequence'][i] for i in old_changed}
    rng=np.random.default_rng(np.random.SeedSequence([20261216,seed,2]))
    accepted_order=[];blocked=[]
    for n,index in enumerate(order,1):
        i=int(index)
        if i in replacements:
            assert compatible(i,replacements[i])
        else:
            for c in rng.permutation(candidates['candidates'][str(i)]):
                if compatible(i,str(c)):
                    replacements[i]=str(c);break
            else:blocked.append(i);continue
        accepted_order.append(i)
        if n%500==0:print(f'seed {seed}: audited {n}/{len(order)} positions',flush=True)
    assert set(accepted_order[:436])==old_changed
    feasibility.append(dict(seed=seed,eligible_denominator=len(eligible),maximum_count=len(accepted_order),maximum_rate=len(accepted_order)/len(eligible),blocked_indices=blocked))
    (ROOT/'outputs/feasibility.json').write_text(json.dumps(feasibility,indent=2))
    print(f'seed {seed}: maximum {len(accepted_order)}/{len(eligible)}; blocked {blocked}',flush=True)
    counts=[int(np.floor(r*len(eligible))) for r in [.30,.50,.75]]+[len(accepted_order)]
    assert len(accepted_order)>=max(counts[:3]),'Cannot reach a requested rate under unchanged constraints.'
    for rate,count,label in zip([.30,.50,.75,len(accepted_order)/len(eligible)],counts,['30pct','50pct','75pct','maxpct']):
        changed=set(accepted_order[:count])
        assert old_changed<=changed
        seq=[replacements[i] if i in changed else w['word'] for i,w in enumerate(words)]
        assert all(seq[i]==original['word_sequence'][i] for i in old_changed)
        altered,new_spans=reconstruct(seq)
        ids,first,last,token_counts=encode(altered,new_spans)
        assert np.array_equal(token_counts,old_counts) and np.array_equal(first,old_first) and np.array_equal(last,old_last),'Combined full-text token audit failed; stop before extraction.'
        allowed=np.zeros(len(ids),bool)
        for i in changed:allowed[old_first[i]:old_last[i]+1]=True
        assert not np.any((ids!=old_ids)&~allowed)
        assert len(ids)==len(old_ids)
        doc=nlp(altered);tags={(t.idx,t.idx+len(t.text)):t for t in doc}
        records=[]
        for i in sorted(changed):
            t=tags.get(new_spans[i]);new_pos=t.pos_ if t else 'UNMAPPED';new_tag=t.tag_ if t else 'UNMAPPED'
            records.append(dict(word_index=i,original=words[i]['word'],replacement=seq[i],original_pos=table.loc[i,'pos'],replacement_pos=new_pos,original_tag=table.loc[i,'tag'],replacement_tag=new_tag,pos_preserved=new_pos==table.loc[i,'pos'],tag_preserved=new_tag==table.loc[i,'tag'],is_content=bool(table.loc[i,'is_content'])))
        records=pd.DataFrame(records)
        affected=[i for i,target in enumerate(last) if np.any(ids[max(0,target-31):target+1]!=old_ids[max(0,target-31):target+1])]
        name=f'random_{label}_seed{seed}';folder=OUT/name;folder.mkdir(exist_ok=True)
        payload=dict(condition=name,kind='random',seed=seed,requested_rate=rate,rate_label=label,
            eligible_positions=len(eligible),substitutions=count,actual_eligible_rate=count/len(eligible),timed_word_rate=count/3309,
            reference_transcript_sha256=reference_hash,perturbed_transcript_sha256=hashlib.sha256(altered.encode()).hexdigest(),
            text=altered,word_sequence=seq,changed_indices=sorted(changed),word_spans=new_spans,target_last_token=last.tolist(),
            affected_indices=affected,full_text_token_audit_passed=True,original_15pct_changes_preserved=True,
            blocked_candidate_positions=blocked,altered_context_pos_mismatches=int((~records.pos_preserved).sum()),
            altered_context_tag_mismatches=int((~records.tag_preserved).sum()),
            design_sha256=hashlib.sha256((ROOT/'design.json').read_bytes()).hexdigest())
        (folder/'manifest.json').write_text(json.dumps(payload,indent=2,ensure_ascii=False))
        records.to_csv(folder/'substitutions.csv',index=False)
        summary.append({k:payload[k] for k in ['condition','seed','requested_rate','substitutions','actual_eligible_rate','timed_word_rate','altered_context_pos_mismatches','altered_context_tag_mismatches']}|{'affected_gpt2_windows':len(affected)})
        pd.DataFrame(summary).to_csv(OUT/'condition_summary.csv',index=False)
        print(f'Saved {name}: {count} substitutions, {count/3309:.4%} of timed words, {len(affected)} affected GPT-2 windows',flush=True)
assert len(summary)==20
print('All twenty high-rate manifests passed token and nesting audits.',flush=True)
