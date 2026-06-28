# Nepali / English Tokenization Diagnostics Documentation

## Overview

This document captures the full workflow and findings from the tokenization diagnostics in the repository.
It is based on:

- `notebooks/tokenization_comparison.ipynb`
- `notebooks/extra_diagnostics .ipynb`
- tokenized dataset files in `data/tokenized/mixed_dual_tokenized.json` and `data/tokenized/not_mixed_dual_tokenized.json`

The diagnostics analyze how Nepali text is tokenized by Llama 3.1 and compare it with English tokenization, with a focus on:

- fragmentation ratios
- verb-stem tokenization
- word-order variant consistency
- Nepali role-marker token boundaries
- English vs Nepali token efficiency
- extraction strategy recommendations

## Data and Tokenization Schema

### Tokenized outputs

The part-1 tokenization output is a dual-tokenizer schema. Each record contains:

- `sheet`: dataset partition (`English`, `Nepali`, `Nepali_Control`)
- `sentence_id`
- `language`
- `tense`
- `text`
- `llama_tokens`, `llama_token_count`, `llama_frag_ratio`, `llama_over_limit`
- `nepali_tokens`, `nepali_token_count`, `nepali_frag_ratio`, `nepali_over_limit`
- `word_count`
- `frag_ratio_improvement`

The files are:

- `data/tokenized/mixed_dual_tokenized.json`
- `data/tokenized/not_mixed_dual_tokenized.json`

The dataset contains 2,520 combined rows and three sheets: `English`, `Nepali`, and `Nepali_Control`.

## Bridge Logic: Rebuilding a Flat Diagnostic Schema

`extra_diagnostics .ipynb` uses a bridge cell to adapt the dual-tokenizer output into the diagnostic schema expected by D5–D10.

### Bridge behavior

1. Installs missing dependencies:
   - `transformers`
   - `sentencepiece`
   - `huggingface_hub`
   - `pandas`

2. Chooses the tokenizer to analyze:
   - `TOKENIZER_CHOICE = "llama"`
   - or `TOKENIZER_CHOICE = "nepali"`

3. Rebuilds a combined `df` from either:
   - in-memory `all_results`, or
   - saved JSON files `*_dual_tokenized.json`

4. Aliases tokenizer-specific columns to generic diagnostic names:
   - `token_count` ← `llama_token_count` or `nepali_token_count`
   - `fragmentation_ratio` ← `llama_frag_ratio` or `nepali_frag_ratio`
   - `over_limit` ← `llama_over_limit` or `nepali_over_limit`

5. Loads the corresponding live tokenizer object:
   - `llama_tok` from `meta-llama/Llama-3.1-8B`
   - `nepali_tok` from `Shushant/nepaliBERT`

6. Sets `TEXT_COL = "text"` and `CONTEXT_LIMIT` based on the tokenizer.

### Bridge code snippet

```python
from pathlib import Path
import pandas as pd

TOKENIZER_CHOICE = "llama"          # "llama" or "nepali"
assert TOKENIZER_CHOICE in {"llama", "nepali"}
_prefix = TOKENIZER_CHOICE

if "all_results" in globals() and all_results:
    df = pd.concat(
        [d.assign(source_file=k) for k, d in all_results.items()],
        ignore_index=True,
    )
else:
    _ROOT = globals().get("ROOT", Path("..").resolve())
    _TOKENIZED_DIR = globals().get("TOKENIZED_DIR", _ROOT / "data" / "tokenized")
    _files = sorted(_TOKENIZED_DIR.glob("*_dual_tokenized.json"))
    df = pd.concat(
        [pd.read_json(f).assign(source_file=f.stem.replace("_dual_tokenized", "")) for f in _files],
        ignore_index=True,
    )

_required = [f"{_prefix}_token_count", f"{_prefix}_frag_ratio", f"{_prefix}_over_limit"]
_missing = [c for c in _required if c not in df.columns]
if _missing:
    raise KeyError(f"Expected column(s) {_missing} not found in df.")

df["token_count"] = df[f"{_prefix}_token_count"]
df["fragmentation_ratio"] = df[f"{_prefix}_frag_ratio"]
df["over_limit"] = df[f"{_prefix}_over_limit"]

TEXT_COL = "text"
CONTEXT_LIMIT = 8192 if _prefix == "llama" else 512

_existing_name = {"llama": "llama_tok", "nepali": "nepali_tok"}[_prefix]
if _existing_name in globals():
    tokenizer = globals()[_existing_name]
else:
    from transformers import AutoTokenizer
    _model_id = ("meta-llama/Llama-3.1-8B" if _prefix == "llama" else "Shushant/nepaliBERT")
    tokenizer = AutoTokenizer.from_pretrained(_model_id, use_fast=True, token=True if _prefix == "llama" else {})
```

## Diagnostics Summary

The notebooks perform diagnostics D5 through D10. Each diagnostic is described below, along with the actual results computed from the saved tokenized dataset.

### D5 — Case-Marker Fragmentation by Tense

Goal: determine whether Nepali fragmentation is concentrated in a particular tense.

Implementation:

- Filter `sheet` values to `Nepali` and `Nepali_Control`
- Group by `tense`
- Compute mean/median/min/max/count of `fragmentation_ratio`
- If `tense` is absent, infer tense from Nepali verb suffix patterns

Actual result:

| tense   | mean  | median | min | max   | count |
|--------|-------|--------|-----|-------|-------|
| future | 4.365 | 4.333  | 3.5 | 5.667 | 300   |
| past   | 3.972 | 4.000  | 2.0 | 5.000 | 720   |
| present| 3.863 | 3.750  | 3.0 | 5.333 | 300   |

- Worst tense: `future`
- Best tense: `present`
- Delta: `0.502`

Interpretation: future-tense forms fragment meaningfully more than present-tense forms, suggesting that complex future verb stems are a tokenization risk factor.

### D6 — Verb-Stem Fragmentation

Goal: identify which final verb stems fragment the most under Llama tokenization.

Implementation:

- Extract the last word from each Nepali sentence as the verb
- Tokenize those verbs with the selected tokenizer
- Count verb token length
- Rank verbs by token count and frequency

Actual result:

- Unique verb stems: `148`
- Most-fragmented verbs included examples such as `फ्याँक्नेछे` with 8 tokens and `पठाउनेछे` with 7 tokens.
- Only one one-token verb stem was found:
  - `आई`

Interpretation: Nepali verb stems often fragment into many sub-tokens. This strongly supports using span averaging rather than only the first sub-token for verb position extraction.

### D7 — Word-Order Variant Consistency Check

Goal: measure how much tokenization changes when the same Nepali words are reordered.

Implementation:

- Canonicalize each Nepali sentence by sorting its whitespace-separated words
- Group variants by the sorted-word signature
- Compute fragmentation spread per scenario: `max - min`

Actual result:

- Scenarios analyzed: `285`
- Mean spread: `0.1015`
- Median spread: `0.0`
- 75th percentile: `0.25`
- Max spread: `0.6667`
- Scenarios with spread > `0.5`: `3`

Top high-spread example keys included permutations of words such as:

- `डराउनेछे लक्ष्मीलाई सुनिता`
- `डरायो लक्ष्मीलाई सुनिताले`
- `डराउँछे लक्ष्मीलाई सुनिता`

Interpretation: Word order usually has a small effect, but rare cases with high spread exist. Extraction should avoid hard-coded positional assumptions and instead use token-span or offset-based matching.

### D8 — Role-Marker Boundary Analysis (`-ले`, `-लाई`)

Goal: check how Nepali role-marker suffixes fragment and whether noun length predicts fragmentation.

Implementation:

- Identify words ending with `ले` or `लाई`
- Tokenize each marked word
- Compute token count distributions and noun-length correlation
- Report top worst and best tokenized words

Actual result:

#### Marker `-ले`
- sentences containing the marker: `600`
- token count distribution:
  - 3 tokens: 2 words
  - 4 tokens: 10 words
  - 5 tokens: 14 words
  - 6 tokens: 3 words
  - 7 tokens: 1 word
- correlation noun length vs token count: `0.691`
- worst tokenized examples: `द्रौपदीले` (7 tokens), `अर्जुनले` (6 tokens)
- best tokenized examples: `रामले` (3 tokens), `हरिले` (3 tokens)

#### Marker `-लाई`
- sentences containing the marker: `1200`
- same token count distribution as `-ले` for the sample results
- correlation noun length vs token count: `0.691`
- worst tokenized examples: `द्रौपदीलाई` (7 tokens), `लक्ष्मीलाई` (6 tokens)
- best tokenized examples: `हरिलाई` (3 tokens), `रामलाई` (3 tokens)

Interpretation: Role markers are not tokenized as a single unit in many cases, and longer noun stems increase token count. This means extraction should pool hidden states across the full marked word rather than isolating the suffix alone.

### D9 — English vs Nepali Token Efficiency Ratio

Goal: quantify how much more expensive Nepali is compared to English in Llama tokenization.

Implementation:

- Compare mean fragmentation ratios for English and Nepali
- Compute quantiles for both languages
- Compute token count needed for 95% coverage

Actual result:

| measure | English | Nepali |
|--------|---------|--------|
| mean fragmentation ratio | 1.2257 | 4.1125 |
| cost ratio | — | 3.3552× |
| 10th percentile | 1.125 | 3.500 |
| 25th percentile | 1.1429 | 3.750 |
| 50th percentile | 1.2000 | 4.000 |
| 75th percentile | 1.2500 | 4.3333 |
| 90th percentile | 1.3333 | 4.6667 |
| 95th percentile | 1.5000 | 5.000 |
| 99th percentile | 2.0000 | 5.3333 |
| 95th-pct sentence token count | 9 | 17 |

Interpretation: Nepali costs roughly `3.36×` more tokens per sentence than English. A conservative `max_length` recommendation is `17` tokens for 95% Nepali coverage, and actual 99th percentile sentence length is `18` tokens.

### D10 — Extraction Strategy Recommendation

Goal: combine diagnostic findings into practical extraction guidance.

Implementation:

- summarize English and Nepali fragmentation
- check whether the Nepali case marker `ले` is intact under tokenizer
- compute max sentence tokens, 99th percentile, context-limit breaches

Actual result:

- English frag mean: `1.2257`
- Nepali frag mean: `4.0364`
- `-ले` intact rate: `0`% (always fragmented)
- max sentence tokens: `19`
- 99th percentile sentence tokens: `18`
- sequences over limit: `0`

Recommendations from diagnostics:

- English indexing can use the first sub-token, because fragmentation is low.
- Nepali indexing must use span averaging over all sub-tokens of a word.
- For `-ले` and `-लाई`, pool the full marked word's token embeddings instead of isolating the suffix.
- Use `max_length = 18` tokens for safe padding/truncation in this dataset.
- No sequences exceed the Llama 3.1 context limit of 8192 tokens.
- Avoid hard-coded word-index extraction; instead use position-agnostic span extraction or offset mappings.
- Normalize Nepali hidden states by sub-token count before comparing to English.

## Practical Documentation Notes

### What this means for a pipeline

- Nepali text is significantly more expensive than English in the same model.
- The tokenization cost is not uniform across tense and verb stem morphology.
- Complex future-tense verb forms and long noun+marker words are the highest risk for over-fragmentation.
- Role markers `-ले` and `-लाई` are best treated as part of the full marked word.
- Word order introduces only modest tokenization variation most of the time, but edge cases exist.

### Recommended pipeline strategy

1. Rebuild the dual-tokenized diagnostic schema using the Bridge cell.
2. Choose `TOKENIZER_CHOICE = "llama"` for Llama-specific analysis, or `"nepali"` for the BERT-style tokenizer.
3. Use span averaging for Nepali token positions.
4. Use first-subtoken indexing only for English.
5. Set `max_length` near `p99` of the sentence token counts (`18` tokens for this dataset).
6. Document that Nepali hidden-state comparisons should be normalized by sub-token count.

## Suggested documentation structure for reports

- Introduction
- Data sources and tokenization schema
- Bridge methodology
- Diagnostic results and interpretation
- Extraction strategy recommendations
- Practical guidance for implementation

## Notes

- The documented results are based on Llama 3.1 tokenizer analysis using the saved dual-tokenized dataset.
- If the dataset is re-tokenized with a different model, rerun the same diagnostics and update the recommendations.
- This documentation is intentionally explicit about which code is part of the bridge vs. which code is part of D5–D10 diagnostics.
