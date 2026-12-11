"""Tokenize reference story and audit existing M3 splits. No model inference."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent
M2, M3 = ROOT.parent / 'preprocessing', ROOT.parent / 'reference'
OUT = ROOT / 'outputs'
OUT.mkdir(exist_ok=True)
check = json.loads((OUT / 'qwen_single_window_check.json').read_text())
assert check['passed'] and check['extraction_batch_size'] == 1 and not check['padding']
reference = json.loads((M2 / 'narratives_catalog/stimuli/gentle/tunnel/align.json').read_text())
text, words = reference['transcript'], reference['words']
gpt_meta = json.loads((M2 / 'outputs/gpt2_extraction_metadata.json').read_text())
text_hash = hashlib.sha256(text.encode()).hexdigest()
assert text_hash == gpt_meta['transcript_sha256']
from model_paths import checkpoint_record
check['local_snapshot'] = checkpoint_record()['local_snapshot']
tokenizer = AutoTokenizer.from_pretrained(check['local_snapshot'], local_files_only=True, use_fast=True)
encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
ids = np.array(encoded['input_ids'], dtype=np.int64)
offsets = np.asarray(encoded['offset_mapping'], dtype=np.int64)
assert len(ids) == len(offsets) and len(words) == 3435
rows = []
for i, word in enumerate(words):
    start, end = word['startOffset'], word['endOffset']
    assert text[start:end] == word['word']
    tokens = np.flatnonzero((offsets[:, 0] < end) & (offsets[:, 1] > start))
    assert len(tokens) > 0, (i, word['word'])
    last = int(tokens[-1])
    assert offsets[last, 1] <= end, (i, word['word'], 'token extends beyond target')
    first = max(0, last - 31)
    rows.append(dict(word_index=i, word=word['word'], target_token_count=len(tokens),
                     window_token_count=last-first+1, context_start_character=int(offsets[first,0]),
                     target_end_character=end, target_last_token=last))
alignment = pd.DataFrame(rows)
alignment.to_csv(OUT / 'qwen_token_alignment.csv', index=False)
np.savez_compressed(OUT / 'qwen_reference_tokenization.npz', input_ids=ids, offsets=offsets,
                    target_last_token=alignment.target_last_token.to_numpy())
with np.load(M2 / 'data/processed/glove_reference.npz') as source:
    frames = source['word_frames'].copy()
assert len(frames) == len(words)
ends = np.array([w['endOffset'] for w in words])
previous_timed = np.maximum.accumulate(np.where(frames >= 0, np.arange(len(words)), -1))
timed = np.flatnonzero(frames >= 0)
assert np.all(np.diff(frames[timed]) >= 0)
first_word = np.searchsorted(ends, alignment.context_start_character.to_numpy(), side='right')
assert np.all(first_word <= np.arange(len(words)))
N, DELAYS = 1040, [2,3,4,5]
context_start = np.arange(N)
for i in timed:
    previous = previous_timed[first_word[i]]
    earliest = int(frames[previous]) if previous >= 0 else 0
    context_start[frames[i]] = min(context_start[frames[i]], earliest)
support_start = np.maximum(0, np.arange(N)-max(DELAYS)-1)
support_end = np.maximum(0, np.arange(N)-min(DELAYS)+1)
for frame in range(max(DELAYS), N):
    for delay in DELAYS:
        support_start[frame] = min(support_start[frame], context_start[frame-delay])
outer_blocks = np.array_split(np.arange(N), 5)
inner_windows = np.array_split(np.arange(N), 3)
audits = []
def audit(subject, fold, scope, train, heldout, calendar):
    left = min(int(calendar.min()), int(support_start[heldout].min()))
    right = max(int(calendar.max()), int(support_end[heldout].max()))
    assert not np.intersect1d(train, heldout).size
    overlap = (support_start[train] <= right) & (support_end[train] >= left)
    sources = np.unique(np.concatenate([train-d for d in DELAYS]))
    assert sources.min() >= 0
    pca_overlap = (context_start[sources] <= right) & (sources >= left)
    audits.append(dict(subject=subject, fold=fold, scope=scope,
                       n_train=len(train), n_heldout=len(heldout),
                       training_support_overlap=int(overlap.sum()),
                       pca_source_support_overlap=int(pca_overlap.sum())))
files = sorted((M3 / 'splits').glob('sub-*_fold-*.npz'))
assert len(files) == 105
for path in files:
    subject = path.name.split('_')[0]
    fold = int(path.stem.split('fold-')[1])
    with np.load(path) as split:
        audit(subject, fold, 'outer', split['train'], split['test'], outer_blocks[fold-1])
        for inner in range(int(split['n_inner'])):
            validation = split[f'inner_validation_{inner}']
            calendars = [w for w in inner_windows if np.isin(validation,w).all()]
            assert len(calendars) == 1
            audit(subject, fold, f'inner_{inner}', split[f'inner_train_{inner}'], validation, calendars[0])
audit_table = pd.DataFrame(audits)
audit_table.to_csv(OUT / 'qwen_existing_split_audit.csv', index=False)
passed = bool((audit_table[['training_support_overlap','pca_source_support_overlap']] == 0).all().all())
comparison = pd.read_csv(M2 / 'outputs/gpt2_token_alignment.csv')
assert np.array_equal(comparison.word_index, alignment.word_index)
comparison = comparison[['word_index','context_start_character','window_token_count']].merge(
    alignment[['word_index','context_start_character','window_token_count']],on='word_index',suffixes=('_gpt2','_qwen'))
comparison.to_csv(OUT / 'tokenizer_context_comparison.csv',index=False)
config = dict(model=check['model'], revision=check['revision'], local_snapshot=check['local_snapshot'],
              transcript_sha256=text_hash, device='mps', dtype='float16', extraction_batch_size=1,
              padding=False, attention_implementation='eager', context_tokens_including_target=32,
              hidden_state_index=19, target_pooling='last_subword', pca_components=32, delays=DELAYS,
              layer_rule='Prespecified nearest relative depth to GPT-2 state 8 of 12 blocks: round(28*8/12)=19. Not selected on BOLD outcomes.',
              context_limitation='Equal token budgets do not imply identical word/character context across tokenizers.',
              split_audit_passed=passed, split_source=str(M3 / 'splits'),
              audit_limitation='Conservative timestamp-derived support bounds; untimed words use the preceding timed word, not recovered timing.',
              original_padded_batch_check_passed=False)
(OUT / 'qwen_reference_configuration.json').write_text(json.dumps(config,indent=2)+'\n')
print('Reference words:',len(words))
print('Timed positions:',len(timed))
print('Qwen tokens:',len(ids))
print('GPT-2 windows with 32 tokens:',int(comparison.window_token_count_gpt2.eq(32).sum()))
print('Qwen windows with 32 tokens:',int(comparison.window_token_count_qwen.eq(32).sum()))
print('Words with different context start characters:',int(comparison.context_start_character_gpt2.ne(comparison.context_start_character_qwen).sum()))
print('\n=== Existing split support audit ===')
print(audit_table.groupby(audit_table.scope.str.split('_').str[0])[
    ['training_support_overlap','pca_source_support_overlap']].agg(['sum','max']).to_string())
print('\nFixed extraction setting: hidden_states[19], at most 32 Qwen tokens, FP16, batch size 1.')
print('Existing split audit passed:',passed)
if not passed:
    print('Do not extract/train yet. Common split support must be reviewed before comparing models.')
else:
    print('Existing splits passed the implemented checks. Ready to prepare reference extraction.')
print('No hidden states extracted. No PCA or encoder fitted.')
