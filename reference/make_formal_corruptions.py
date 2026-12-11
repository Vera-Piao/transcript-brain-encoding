"""Generate reproducible perturbations and audit them; no model inference."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import pandas as pd
import spacy
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent
M2 = ROOT.parent / "preprocessing"
DESIGN = ROOT / "outputs/corruption_design"
parser = argparse.ArgumentParser()
parser.add_argument("--context-only", action="store_true",
                    help="Protect a fixed target set and corrupt only other positions.")
args = parser.parse_args()
OUT = ROOT / "outputs" / ("context_corruptions" if args.context_only else "formal_corruptions")
OUT.mkdir(parents=True, exist_ok=True)
candidate_data = json.loads((DESIGN / "replacement_candidates.json").read_text())
table = pd.read_csv(DESIGN / "word_candidate_summary.csv").set_index("word_index")
reference = json.loads((M2 / "narratives_catalog/stimuli/gentle/tunnel/align.json").read_text())
words, text = reference["words"], reference["transcript"]
reference_hash = hashlib.sha256(text.encode()).hexdigest()
assert reference_hash == candidate_data["reference_sha256"]
meta = json.loads((M2 / "outputs/gpt2_extraction_metadata.json").read_text())
tokenizer = AutoTokenizer.from_pretrained(meta["model"], revision=meta["revision"], cache_dir=str(M2 / "models/gpt2"), local_files_only=True, use_fast=True)
nlp = spacy.load("en_core_web_sm")
assert spacy.__version__ == candidate_data["spacy_version"]
assert nlp.meta["version"] == candidate_data["spacy_model_version"]

def encode(document, spans):
    encoded = tokenizer(document, add_special_tokens=False, return_offsets_mapping=True)
    ids = np.asarray(encoded["input_ids"])
    offsets = np.asarray(encoded["offset_mapping"])
    first, last, counts = [], [], []
    for start, end in spans:
        positions = np.flatnonzero((offsets[:, 0] < end) & (offsets[:, 1] > start))
        assert len(positions) and offsets[positions[-1], 1] <= end
        first.append(int(positions[0]))
        last.append(int(positions[-1]))
        counts.append(len(positions))
    return ids, np.asarray(first), np.asarray(last), np.asarray(counts)

spans = [(w["startOffset"], w["endOffset"]) for w in words]
old_ids, old_first, old_last, old_counts = encode(text, spans)
token_check_cache = {}

def preserves_reference_tokens(i, replacement):
    key = (i, replacement)
    if key in token_check_cache:
        return token_check_cache[key]
    start, end = spans[i]
    trial = text[:start] + replacement + text[end:]
    encoded = tokenizer(trial, add_special_tokens=False, return_offsets_mapping=True)
    ids = np.asarray(encoded["input_ids"])
    offsets = np.asarray(encoded["offset_mapping"])
    positions = np.flatnonzero((offsets[:, 0] < start + len(replacement)) & (offsets[:, 1] > start))
    left, right = old_first[i], old_last[i] + 1
    passed = (len(ids) == len(old_ids)
              and np.array_equal(positions, np.arange(left, right))
              and np.array_equal(ids[:left], old_ids[:left])
              and np.array_equal(ids[right:], old_ids[right:]))
    token_check_cache[key] = bool(passed)
    return bool(passed)

eligible = np.asarray(sorted(map(int, candidate_data["candidates"])))
target_indices = np.array([], dtype=int)
if args.context_only:
    # Fixed before drawing corruptions, independent of BOLD and model outcomes.
    # A full 32-token window avoids mixing short-start windows with later targets.
    target_pool = eligible[old_last[eligible] >= 31]
    assert len(target_pool) >= 300
    target_indices = np.sort(np.random.default_rng(20261205).choice(
        target_pool, size=300, replace=False))
    eligible = np.setdiff1d(eligible, target_indices)
    selection = dict(
        seed=20261205, n_targets=300,
        selection_rule="Uniform sample from eligible timed positions with 32-token history; no BOLD selection.",
        target_indices=target_indices.tolist(),
        reference_transcript_sha256=reference_hash,
        remaining_eligible_positions=len(eligible),
        feature_rule="For BOLD evaluation update only protected-target word vectors; retain every non-target reference vector.",
    )
    (OUT / "target_selection.json").write_text(json.dumps(selection, indent=2))
    table.loc[target_indices].to_csv(OUT / "protected_targets.csv")
    print("Fixed protected targets:", len(target_indices))
    print("Remaining eligible corruption positions:", len(eligible))
content = np.asarray([i for i in eligible if bool(table.loc[i, "is_content"])])
timed_count = int(table.valid_timing.sum())
summary = []
for seed in range(5):
    for kind, pool, stream in [("random", eligible, 0), ("content", content, 1)]:
        rng = np.random.default_rng(np.random.SeedSequence([20261204, seed, stream]))
        order = rng.permutation(pool)
        maximum = int(np.floor(0.15 * len(eligible)))
        assert len(pool) >= maximum
        # Shared ordering and choices make the 5% substitutions a subset of 15%.
        replacements = {int(i): str(rng.choice(candidate_data["candidates"][str(i)])) for i in order[:maximum]}
        repaired = 0
        for index in order[:maximum]:
            i = int(index)
            if preserves_reference_tokens(i, replacements[i]):
                continue
            for candidate in rng.permutation(candidate_data["candidates"][str(i)]):
                if preserves_reference_tokens(i, str(candidate)):
                    replacements[i] = str(candidate)
                    repaired += 1
                    break
            else:
                raise RuntimeError(
                    f"No full-text-token-compatible candidate at position {i}: {words[i]['word']!r}. "
                    "Stop and review eligibility; no positions or rate denominators were changed."
                )
        print(f"{kind}, seed {seed}: verified {maximum} choices in reference text; repaired {repaired}", flush=True)
        for rate in (0.05, 0.15):
            count = int(np.floor(rate * len(eligible)))
            changed = set(map(int, order[:count]))
            assert not changed.intersection(target_indices.tolist())
            sequence = [replacements[i] if i in changed else w["word"] for i, w in enumerate(words)]
            chunks, new_spans, cursor, length = [], [], 0, 0
            for i, w in enumerate(words):
                start, end = spans[i]
                assert text[start:end] == w["word"] and start >= cursor
                gap = text[cursor:start]
                chunks.extend([gap, sequence[i]])
                length += len(gap)
                new_spans.append((length, length + len(sequence[i])))
                length += len(sequence[i])
                cursor = end
            chunks.append(text[cursor:])
            perturbed = "".join(chunks)
            ids, first, last, counts = encode(perturbed, new_spans)
            assert np.array_equal(counts, old_counts), "Token counts changed; stop before inference."
            assert np.array_equal(first, old_first) and np.array_equal(last, old_last)
            allowed = np.zeros(len(old_ids), dtype=bool)
            for i in changed:
                allowed[old_first[i]:old_last[i] + 1] = True
            assert len(ids) == len(old_ids) and not np.any((ids != old_ids) & ~allowed)
            # Audit altered-context tags; flags are retained, not silently resampled.
            doc = nlp(perturbed)
            token_by_span = {(t.idx, t.idx + len(t.text)): t for t in doc}
            records = []
            for i in sorted(changed):
                token = token_by_span.get(new_spans[i])
                new_pos = token.pos_ if token is not None else "UNMAPPED"
                new_tag = token.tag_ if token is not None else "UNMAPPED"
                records.append(dict(word_index=i, original=words[i]["word"], replacement=sequence[i],
                                    original_pos=table.loc[i, "pos"], replacement_pos=new_pos,
                                    original_tag=table.loc[i, "tag"], replacement_tag=new_tag,
                                    pos_preserved=new_pos == table.loc[i, "pos"],
                                    tag_preserved=new_tag == table.loc[i, "tag"],
                                    is_content=bool(table.loc[i, "is_content"])))
            records = pd.DataFrame(records)
            affected = [i for i, target in enumerate(last) if np.any(ids[max(0, target - 31):target + 1] != old_ids[max(0, target - 31):target + 1])]
            affected_targets = sorted(set(affected).intersection(target_indices.tolist()))
            for i in target_indices:
                assert sequence[i] == words[i]["word"]
                assert np.array_equal(ids[first[i]:last[i] + 1], old_ids[old_first[i]:old_last[i] + 1])
            name = f"{kind}_{int(rate * 100):02d}pct_seed{seed}"
            folder = OUT / name
            folder.mkdir(exist_ok=True)
            records.to_csv(folder / "substitutions.csv", index=False)
            payload = dict(condition=name, kind=kind, seed=seed, requested_rate=rate,
                           eligible_positions=len(eligible), substitutions=count,
                           actual_eligible_rate=count / len(eligible), timed_word_rate=count / timed_count,
                           reference_transcript_sha256=reference_hash,
                           perturbed_transcript_sha256=hashlib.sha256(perturbed.encode()).hexdigest(),
                           text=perturbed, word_sequence=sequence, changed_indices=sorted(changed),
                           word_spans=new_spans, target_last_token=last.tolist(), affected_indices=affected,
                           full_text_token_audit_passed=True,
                           candidate_token_repairs_in_15pct_set=repaired,
                           altered_context_pos_mismatches=int((~records.pos_preserved).sum()),
                           altered_context_tag_mismatches=int((~records.tag_preserved).sum()))
            if args.context_only:
                payload.update(
                    experiment="context_only_protected_targets",
                    protected_target_indices=target_indices.tolist(),
                    affected_target_indices=affected_targets,
                    n_protected_targets=len(target_indices),
                    target_word_token_audit_passed=True,
                    feature_update_rule="Only protected-target vectors may change; all non-target vectors remain reference.",
                )
            (folder / "manifest.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False))
            row = {k: payload[k] for k in ["condition", "substitutions", "actual_eligible_rate", "timed_word_rate", "altered_context_pos_mismatches", "altered_context_tag_mismatches"]}
            row["content_substitutions"] = int(records.is_content.sum())
            row["affected_gpt2_windows"] = len(affected)
            if args.context_only:
                row["protected_targets"] = len(target_indices)
                row["affected_target_windows"] = len(affected_targets)
            summary.append(row)
            print(f"Saved {name}: {count} substitutions, {row['altered_context_pos_mismatches']} POS flags", flush=True)
pd.DataFrame(summary).to_csv(OUT / "condition_summary.csv", index=False)
print("\n=== Condition summary ===")
print(pd.DataFrame(summary).to_string(index=False))
print("\nAll 20 token audits passed. POS flags require review before embedding extraction.")
print("No embeddings or predictions computed.")
