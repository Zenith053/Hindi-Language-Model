# LMA Assignment 1 — Corpus Collection, Preprocessing & Tokenizer

Monolingual text collection, preprocessing, and tokenizer training for two from-scratch language
models — **Hindi** (`hindi/`, Model H) and **Nepali** (`nepali/`, Model L) — built for pretraining.
Every preprocessing script lives in [`data_preprocessing/`](../data_preprocessing/); collection/
scraping scripts live under `hindi/scripts/` and `nepali/scripts/`. Hindi and Nepali share no code,
data, or output — every script is duplicated per language by convention.

## Large artifacts (Google Drive)

Datasets, tokenized corpora, and other large binary artifacts are not committed to git.

- **Drive folder (datasets, tokenized corpora):** https://drive.google.com/drive/folders/1TMDi6dwRRbXGT1YDR4Edruh8nqgzgjJb?usp=drive_link


## Summary

| | Hindi | Nepali |
|---|---:|---:|
| Final documents (`dataset/final/`) | 2,802,157 | 9,482,114 |
| Final words | 496,787,790 | 495,136,094 |
| Sources | 8 | 12 |
| Tokenizer | SentencePiece Unigram, 10,000 vocab | SentencePiece Unigram, 10,000 vocab |
| **Tokens** (full corpus, not sampled) | **701,049,530** | **726,239,019** |
| Tokenizer fertility | 1.4112 | 1.4667 |
| Manual-collection (tokens) |117,155,792 | 54,885,229|

Both languages clear the ~500M-token pretraining target. 

## Data collection

Sources fall into two buckets: `dataset/imported/` (bulk corpora streamed from HuggingFace,
stopped at a target word count) and `dataset/collected/` (Wikipedia/Wikisource/Wikibooks dumps and
custom web scrapes, assembled one item at a time).

### Hindi — 8 sources

![Hindi final corpus composition by source](figures/hindi_sources.png)

| Source | Type | Docs | Words (raw, as collected) |
|---|---|---:|---:|
| GigaLekh (`Polygl0t/gigalekh-v1`) | imported | 299,864 | 242,843,589 |
| IndicCorpV2 (`ai4bharat/IndicCorpV2`, `hin_Deva`) | imported | 2,139,820 | 122,944,427 |
| IITB IndicMonoDoc (`cfilt/IITB-IndicMonoDoc`, `hin` shard-0) | imported | 166,379 | 60,936,557 |
| Hindi Wikipedia (`hiwiki`) | collected | 141,528 | 50,287,571 |
| Hindi Wikisource (`hiwikisource`, ProofreadPage quality≥3) | collected | 74,982 | ~22.1M |
| PIB press releases (pib.gov.in, Hindi edition) | collected | 3,895 | 3,622,361 |
| Jagran (jagran.com) | collected | 500 | 240,008 |
| Dainik Bhaskar (bhaskar.com) | collected | 500 | 192,964 |
| **Total** | | **~2.83M** | **~503.2M words** |

Wikipedia/Wikisource are extracted from MediaWiki XML dumps (`mwparserfromhell`); PIB/Jagran/
Bhaskar are custom sitemap-crawled scrapers (`hindi_scraper.py`), resumable via a per-source
done-URLs checkpoint.

### Nepali — 12 sources

![Nepali final corpus composition by source](figures/nepali_sources.png)

| Source | Type | Docs | Words (raw, as collected) |
|---|---|---:|---:|
| Sangraha (`ai4bharat/sangraha`, verified `nep`) | imported | ~4.77M | ~200.0M |
| IndicCorpV2 (`ai4bharat/IndicCorpV2`, `npi_Deva`) | imported | ~4.12M | ~150.0M |
| Nepali Text Corpus (HF) | imported | ~0.58M | ~150.0M |
| IITB IndicMonoDoc (`cfilt/IITB-IndicMonoDoc`, `ne`) | imported | 37,983 | 9,996,040 |
| Nepali Wikipedia (`newiki` dump) | collected | 27,311 | 6,775,662 |
| onlinekhabar.com (WordPress REST API) | collected | 9,981 | 3,720,258 |
| nepalnews.com (WordPress REST API) | collected | 9,950 | 2,847,344 |
| nepalpatra.com (WordPress REST API) | collected | 9,980 | 2,593,179 |
| deshsanchar.com (WordPress REST API) | collected | 1,966 | 469,598 |
| Nepali Wikibooks (`newikibooks` dump) | collected | 184 | 496,967 |
| gorkhapatraonline.com (sequential `/news/<id>` sweep) | collected | 200,896 | 8,252,108 |
| ekantipur.com (category-page crawl) | collected | 274,840 | 11,223,142 |
| **Total** | | **~10.05M** | **~546.4M words** |

## Preprocessing

Three stages per language, each reading the previous stage's output, implemented in
[`data_preprocessing/`](../data_preprocessing/):

1. **Clean & normalize** (`preprocess_{hindi,nepali}.py`) — NFC-normalize, strip HTML remnants and
   control characters, collapse whitespace, drop documents under 8 chars / 3 words or under 50%
   Devanagari.
2. **PII, encoding, boilerplate, exact-dedup** (`postprocess_{hindi,nepali}.py`) — `ftfy` encoding
   repair; email/phone redaction; repeated-header/footer stripping; source-specific boilerplate
   removal (PIB release-ID footers and officer-initials lines, "related articles" lines, Wikipedia/
   Wikisource/Wikibooks category tags, Nepalpatra's horoscope block); per-line wrong-script
   filtering (drops stray non-Devanagari lines without discarding the whole document); re-applies
   the length/script floor, then **SHA-256 exact-dedup**, global across all sources for that
   language.
3. **Near-duplicate removal** (`near_dedup_{hindi,nepali}.py`) — MinHash + LSH, 5-word shingles,
   Jaccard ≥ 0.6, on documents with ≥50 words (shorter bulk-import fragments are already
   exact-deduped and pass through). `num_perm=64` for Hindi, `num_perm=64` for Nepali (reduced to
   fit available RAM against Nepali's larger ~2.5M-doc eligible pool).

**Final totals:**

| Stage | Hindi docs | Hindi words | Nepali docs | Nepali words |
|---|---:|---:|---:|---:|
| `cleaned/` (exact-dedup) | 2,810,654 | 498,703,670 | 9,564,597 | 508,234,210 |
| `final/` (+ near-dedup) | 2,802,157 | 496,787,790 | 9,482,114 | 495,136,094 |

### Raw per-source stats (near-dedup stage)

The near-dedup stage is the one place every source's raw in/out/dropped counts are logged
per-source (`near_dedup_{hindi,nepali}.py`, writing `dataset/final/stats.json`), so it's the most
direct per-source view of the cleaning pipeline's effect:

![Hindi % of docs dropped by near-dedup, by source](figures/hindi_dedup_loss.png)

| Source | Docs in | Docs kept | Dropped (near-dup) | Words kept |
|---|---:|---:|---:|---:|
| wikipedia | 140,517 | 137,799 | 2,718 (1.94%) | 47,083,035 |
| wikisource | 74,969 | 74,860 | 109 (0.15%) | 22,082,770 |
| pib_hindi | 3,894 | 3,871 | 23 (0.59%) | 3,422,544 |
| jagran | 500 | 498 | 2 (0.40%) | 233,771 |
| bhaskar | 500 | 500 | 0 (0.00%) | 181,722 |
| gigalekh | 294,611 | 294,477 | 134 (0.05%) | 241,528,060 |
| indiccorp | 2,129,420 | 2,127,196 | 2,224 (0.10%) | 122,431,249 |
| iitb | 166,243 | 162,956 | 3,287 (1.98%) | 59,824,639 |
| **Total** | **2,810,654** | **2,802,157** | **8,497 (0.30%)** | **496,787,790** |

![Nepali % of docs dropped by near-dedup, by source](figures/nepali_dedup_loss.png)

| Source | Docs in | Docs kept | Dropped (near-dup) | Words kept |
|---|---:|---:|---:|---:|
| wikipedia | 27,299 | 26,695 | 604 (2.21%) | 6,361,266 |
| wikibooks | 182 | 177 | 5 (2.75%) | 430,013 |
| onlinekhabar | 9,979 | 9,912 | 67 (0.67%) | 3,695,403 |
| nepalnews | 9,946 | 9,717 | 229 (2.30%) | 2,771,593 |
| nepalpatra | 9,976 | 8,854 | 1,122 (11.25%) | 2,196,843 |
| deshsanchar | 1,964 | 1,696 | 268 (13.65%) | 399,041 |
| sangraha | 4,768,753 | 4,762,196 | 6,557 (0.14%) | 196,286,501 |
| indiccorp | 4,116,995 | 4,075,628 | 41,367 (1.00%) | 137,238,552 |
| nepali_text_corpus | 581,933 | 552,617 | 29,316 (5.04%) | 136,693,790 |
| iitb | 37,570 | 34,622 | 2,948 (7.85%) | 9,063,092 |
| gorkhapatraonline\* | 200,896 | 200,896 | 0 (n/a) | 8,252,108 |
| kantipur_epaper\* | 274,840 | 274,840 | 0 (n/a) | 11,223,142 |
| **Total (10 near-deduped)** | **9,564,597** | **9,482,114** | **82,483 (0.86%)** | **495,136,094** |

\*Added to `dataset/final/` after the near-dedup run above, not yet passed through
`near_dedup_nepali.py` — `sangraha` was trimmed from 4,762,196 to 4,286,460 docs (196.3M → 176.8M
words) at the same time, post-hoc, to hold the language's total corpus size steady while these two
scraped sources were folded in; the **Total** row and the "Final totals" table above both already
reflect that trim, so they match the current `dataset/final/` on disk.

`deshsanchar` (13.65%) and `nepalpatra` (11.25%) lost the largest share of their docs to near-dedup
— both are low-volume news sources prone to templated/wire-service content — followed by Hindi's
`iitb` and `wikipedia` (~2% each) and Nepali's `iitb` (7.85%) and `nepali_text_corpus` (5.04%,
genuine duplication in that bulk import).

### Manual vs. downloaded split

![Manual-collection share vs. the 20% requirement](figures/manual_vs_downloaded.png)

| | Hindi | Nepali |
|---|---:|---:|
| Manual/scraped tokens | 117,155,792 (16.7%) | 54,885,229 (7.6%) |
| Downloaded/bulk tokens | 583,893,738 (83.3%) | 671,353,790 (92.4%) |

Manual = custom scraping/collection code in this repo (`pib_hindi`, `jagran`, `bhaskar`,
`wikipedia`, `wikisource` for Hindi; `wikipedia`, `wikibooks`, `onlinekhabar`, `nepalnews`,
`nepalpatra`, `deshsanchar`, `gorkhapatraonline`, `ekantipur` for Nepali). Downloaded = bulk
corpora imported as-is (`gigalekh`, `indiccorp`, `iitb` for Hindi; `sangraha`, `indiccorp`,
`nepali_text_corpus`, `iitb` for Nepali).

## Tokenizer

**Final choice: SentencePiece Unigram, 10,000 vocab, `byte_fallback=True`**, trained separately per
language on a strict-quality, English-free, link-free corpus distinct from the pretraining corpus
(`{hindi,nepali}/train/dataset/corpus.txt`) — the tokenizer's vocabulary should be almost entirely
Devanagari, so training on English-free data means no merge budget is wasted on English subwords;
`byte_fallback=True` still lets the trained tokenizer handle the pretraining corpus's natural
code-mixed English losslessly at encode time, via raw-byte fallback instead of `<unk>`.

**Tokenizer-corpus construction** (`build_tokenizer_corpus_{hindi,nepali}.py`): every document is
NFC-normalized, has URLs and English-containing lines stripped, then must clear a strict floor
(`MIN_WORDS=30`, `MIN_CHARS=100`, `DEVANAGARI_MIN_RATIO=0.75`). Sampled to a **~20M-word budget**,
split across sources by **√(source size)** rather than linear-proportional — the largest bulk
sources (gigalekh/indiccorp for Hindi; sangraha/indiccorp/nepali_text_corpus for Nepali) are large
enough that proportional sampling would dominate the mix and reproduce a narrow-domain vocabulary.
Hindi's `pib_hindi` is kept in full (curated, cleanly-formatted data) rather than sampled; the
remaining ~18M-word budget is split across the other 7 sources. Nepali splits the full ~20M budget
across all 12 sources. Current corpus: **20,001,374 words** (Hindi, 8 sources), **20,005,598
words** (Nepali, 12 sources).

**Training**: `model_type` swept over `bpe` and `unigram`; `character_coverage=0.9995`;
`normalization_rule_name="identity"` (the corpus is already NFC-normalized upstream, so
SentencePiece's default re-normalization is disabled). Evaluated via fertility (tokens/word) and
compression (chars/token) on 2,000-doc-per-source samples from `dataset/final/`
(`eval_tokenizer_{hindi,nepali}.py`).

### BPE vs. Unigram

<table><tr>
<td><img src="figures/hindi_fertility.png" width="380"></td>
<td><img src="figures/nepali_fertility.png" width="380"></td>
</tr></table>

**Hindi** (held-out fertility / chars-per-token):

| Vocab | BPE fertility | Unigram fertility | BPE chars/tok | Unigram chars/tok |
|---:|---:|---:|---:|---:|
| 10K | 1.490 | **1.465** | 3.524 | **3.583** |
| 15K | 1.418 | **1.400** | 3.704 | **3.751** |
| 20K | 1.376 | **1.364** | 3.816 | **3.850** |

**Nepali** (overall fertility / chars-per-token):

| Vocab | BPE fertility | Unigram fertility | BPE chars/tok | Unigram chars/tok |
|---:|---:|---:|---:|---:|
| 10K | 1.612 | **1.587** | 4.074 | **4.139** |
| 15K | 1.514 | **1.495** | 4.339 | **4.393** |
| 20K | 1.456 | **1.444** | 4.511 | **4.549** |

**Unigram wins every comparison point** — both metrics, both languages, all 3 sizes (12/12), by a
modest but consistent margin (~1–2% better fertility, ~1–1.5% better compression), matching the
general claim that Unigram suits morphologically rich languages like Hindi/Nepali slightly better
than greedy BPE merges. **10,000** was chosen as the final vocab size (within the assignment's
recommended range) since fertility/compression gains beyond it are small relative to
embedding-table cost (10K→20K gains 0.114 Hindi fertility; 20K→60K, three times the vocab, gains
only another 0.095).

Final models: `{hindi,nepali}/tokenizer/{hindi,nepali}_unigram_10000.{model,vocab}`.

### Token-frequency, examples, and unknown-token statistics

Measured on the final `{hindi,nepali}_unigram_10000.model` via
`data_preprocessing/tokenizer_report_{hindi,nepali}.py` (2,000-doc sample per source). Full
per-piece counts and example encodings: `{hindi,nepali}/tokenizer/
{hindi,nepali}_unigram_10000_freq_report.json`.

<table><tr>
<td><img src="figures/hindi_token_freq.png" width="380"></td>
<td><img src="figures/nepali_token_freq.png" width="380"></td>
</tr></table>

| | Hindi | Nepali |
|---|---:|---:|
| Distinct pieces used (of 10,000) | 9,897 (99.0%) | 9,918 (99.2%) |
| Top-30 pieces' share of all tokens | 30.2% | 23.1% |
| True `<unk>` rate | 0.0000% | 0.0000% |
| Byte-fallback rate | 3.42% | 3.05% |

Both vocabularies get near-total use from a per-source sample alone (>99%). True `<unk>` is exactly
0% for both, by construction of `byte_fallback=True` — every character is representable, either by
a native vocab piece or a raw UTF-8 byte piece (`<0xXX>`). The byte-fallback rate (the more
informative unknown-token number) tracks each corpus's ~2–3% code-mixed English content.

**Worked examples** (real sentences from `dataset/final/`):

- Hindi, pib_hindi: "केंद्रीय मंत्री आज नई दिल्ली में हीरो मोटोकोर्प के पहले फ्लेक्स-फ्यूल मोटरसाइकिल के लॉन्च के अवसर पर ये बातें कही।"
  → `▁केंद्रीय ▁मंत्री ▁आज ▁नई ▁दिल्ली ▁में ▁ही रो ▁मो टो को र्प ▁के ▁पहले ▁फ्ल ेक्स - फ्यू ल ▁मोटरसाइकिल ▁के ▁लॉन्च ▁के ▁अवसर ▁पर ▁ये ▁बातें ▁कही ।` (20 words → 29 tokens, fertility 1.450)
- Nepali, onlinekhabar: "फिफा विश्वकप २०२६ को आज राती अमेरिका र क्यानडामा उद्घाटन समारोह आयोजना हुँदैछ ।"
  → `▁फिफा ▁विश्वकप ▁२० २६ ▁को ▁आज ▁राती ▁अमेरिका ▁र ▁क्यानडा मा ▁उद्घाटन ▁समारोह ▁आयोजना ▁हुँदैछ ▁।` (14 words → 16 tokens, fertility 1.143)

  ## Splits

Document-level, stratified per source, deterministic hash-based assignment — same seed every run,
so splits are reproducible without storing random state. Recorded in
`{hindi,nepali}/dataset/splits/split_ids.json` (exactly which (source, line-index) pairs belong to
val/test) plus a `split_manifest.json` with per-source doc/word counts. **98% / 1% / 1%**
train/val/test.

| | Hindi | Nepali |
|---|---:|---:|
| Train docs | 2,746,476 | 9,292,425 |
| Val docs / words | 27,540 / 4,833,783 | 94,742 / 5,005,502 |
| Test docs / words | 28,141 / 4,926,351 | 94,947 / 4,937,980 |

Val and test are materialized directly (`dataset/splits/{val,test}.jsonl`). **Train is not
duplicated on disk** — `split_ids.json` records only which (source, line-index) pairs are val/test,
and train is defined as everything in `dataset/final/` not listed there, avoiding a second copy of
~98% of the corpus.

## Reproduction

```bash
# from Assignment1/, using the project venv
myenv/bin/python data_preprocessing/preprocess_hindi.py
myenv/bin/python data_preprocessing/postprocess_hindi.py
myenv/bin/python data_preprocessing/near_dedup_hindi.py
myenv/bin/python data_preprocessing/build_tokenizer_corpus_hindi.py
myenv/bin/python data_preprocessing/train_tokenizer_hindi.py
myenv/bin/python data_preprocessing/eval_tokenizer_hindi.py
myenv/bin/python data_preprocessing/tokenizer_report_hindi.py
# same pattern with _nepali for Model L
```
