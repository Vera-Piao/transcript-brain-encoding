"""Prepare candidates only; does not run embeddings or predictions."""
from pathlib import Path
import hashlib
import json
import re
import pandas as pd
import spacy
from transformers import AutoTokenizer
from wordfreq import zipf_frequency

ROOT = Path(__file__).resolve().parent
M2 = ROOT.parent / "preprocessing"
OUT = ROOT / "outputs/corruption_design"
OUT.mkdir(parents=True, exist_ok=True)
reference = json.loads((M2 / "narratives_catalog/stimuli/gentle/tunnel/align.json").read_text())
coverage = pd.read_csv(M2 / "outputs/glove_coverage.csv")
words, text = reference["words"], reference["transcript"]
assert len(words) == len(coverage)
nlp = spacy.load("en_core_web_sm")
doc = nlp(text)
tokens_by_span = {(t.idx, t.idx + len(t.text)): t for t in doc}
meta = json.loads((M2 / "outputs/gpt2_extraction_metadata.json").read_text())
tokenizer = AutoTokenizer.from_pretrained(meta["model"], revision=meta["revision"], cache_dir=str(M2 / "models/gpt2"), local_files_only=True)
content_pos = {"NOUN", "PROPN", "VERB", "ADJ", "ADV"}
rows = []
for i, word in enumerate(words):
    start, end = word["startOffset"], word["endOffset"]
    assert text[start:end] == word["word"]
    token = tokens_by_span.get((start, end))
    normalized = str(coverage.iloc[i]["normalized_word"])
    rows.append(dict(word_index=i, word=word["word"], normalized_word=normalized,
                     pos=token.pos_ if token is not None else "",
                     tag=token.tag_ if token is not None else "",
                     lemma=token.lemma_.lower() if token is not None else "",
                     is_content=token is not None and token.pos_ in content_pos,
                     zipf=zipf_frequency(normalized, "en"),
                     exact_glove=coverage.iloc[i]["vector_source"] == "exact",
                     valid_timing=bool(coverage.iloc[i]["valid_timing"]),
                     aligned_known=word.get("alignedWord") != "<unk>",
                     alphabetic=bool(re.fullmatch(r"[a-z]+", normalized))))
table = pd.DataFrame(rows)
# Candidate tags come from occurrences in the reference story, not isolated words.
vocab = table.loc[table.exact_glove & table.alphabetic & table.tag.ne("")].drop_duplicates(["normalized_word", "tag", "lemma"])
candidate_map = {}
for row in table.itertuples():
    if not (row.exact_glove and row.alphabetic and row.valid_timing and row.aligned_known and row.tag):
        continue
    candidates = vocab.loc[
        vocab.tag.eq(row.tag) & vocab.pos.eq(row.pos)
        & vocab.normalized_word.ne(row.normalized_word) & vocab.lemma.ne(row.lemma)
        & vocab.normalized_word.str.len().sub(len(row.normalized_word)).abs().le(2)
        & vocab.zipf.sub(row.zipf).abs().le(1.0)
    ]
    source_count = len(tokenizer.encode(" " + row.word, add_special_tokens=False))
    accepted = set()
    for candidate in candidates.normalized_word:
        replacement = candidate.upper() if row.word.isupper() else candidate.capitalize() if row.word.istitle() else candidate
        if len(tokenizer.encode(" " + replacement, add_special_tokens=False)) == source_count:
            accepted.add(replacement)
    if accepted:
        candidate_map[str(row.word_index)] = sorted(accepted)
table["n_candidates"] = [len(candidate_map.get(str(i), [])) for i in table.word_index]
table["eligible"] = table.n_candidates.gt(0)
table.to_csv(OUT / "word_candidate_summary.csv", index=False)
payload = dict(reference_sha256=hashlib.sha256(text.encode()).hexdigest(),
               spacy_version=spacy.__version__, spacy_model_version=nlp.meta["version"],
               content_pos=sorted(content_pos), candidates=candidate_map,
               rules=dict(same_reference_pos_and_tag=True, different_lemma=True,
                          max_length_difference=2, max_zipf_difference=1.0,
                          isolated_case_preserved_gpt2_token_count=True),
               limitations=["Automatic reference-context POS tags can be wrong.",
                            "Replacement POS in the altered context is not yet checked.",
                            "Full-transcript tokenization must be audited after substitution.",
                            "Candidate vocabulary is restricted to this story."])
(OUT / "replacement_candidates.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False))
eligible = table.loc[table.eligible]
print("Transcript positions:", len(table))
print("Eligible positions:", len(eligible))
print("Eligible content positions:", int(eligible.is_content.sum()))
print("\nEligible POS distribution:")
print(eligible.groupby("pos").size().to_string())
print("\nCandidate counts:")
print(eligible.n_candidates.describe().round(1).to_string())
for rate in (0.05, 0.15):
    k = int(rate * len(eligible))
    print(f"{rate:.0%}: {k} replacements per condition; content pool sufficient: {int(eligible.is_content.sum()) >= k}")
print("\nSaved candidate tables only. No substitutions or model predictions made.")
