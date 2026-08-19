# LMA Individual Project — Building and Analyzing Monolingual Transformer LMs

Two fully independent monolingual language models:

| | Model H (higher-resource) | Model L (lower-resource) |
|---|---|---|
| Language | Hindi | Nepali |
| Directory | [`hindi/`](hindi/) | [`nepali/`](nepali/) |
| Tokenizer | SentencePiece Unigram, 10K vocab | SentencePiece Unigram, 10K vocab |

No data, tokenizer, vocabulary, or weights are shared between the two languages at any stage.

## Language selection

**Model H — Hindi.** Chosen as the higher-resource language for the breadth and diversity of
public text available: Wikipedia and Wikisource dumps, government press releases (PIB), two
major news outlets (Jagran, Bhaskar) via custom scrapers, plus large bulk corpora (IndicCorpV2,
GigaLekh, IITB-IndicMonoDoc). This mix spans encyclopedic, government, journalistic, and general
web text, giving the corpus genre diversity beyond just raw token count.

**Model L — Nepali.** Selected from the required lower-resource list. Despite being the
lower-resource tier for this project, Nepali still has meaningfully more public corpora available
(Sangraha, IndicCorpV2, a dedicated Nepali-Text-Corpus, IITB-IndicMonoDoc, Nepali Wikipedia/
Wikibooks, and four independent news scrapers) than most other options on the allowed list,
making a ~500M-token target achievable without relying on a single dominant source.

## Repository layout

```
Assignment1/
  hindi/            # Model H — see hindi/
    scripts/        # collection/scraping
    dataset/        # collected -> imported -> cleaned -> final -> splits -> tokenized
    tokenizer/      # trained SentencePiece models + vocab (BPE & Unigram, 10K/15K/20K, +40K/60K BPE)
    train/          # tokenizer-training corpus (corpus.txt)
  nepali/           # Model L — see nepali/ (same shape)
  data_preprocessing/  # shared-shape, independently-implemented pipeline for both languages
  report/           # Report.md — full pipeline writeup, decisions, known gaps
  ocr_pipeline/      # OCR extraction tooling (from an earlier iteration of this project; not
                      # currently wired into the Hindi/Nepali corpora — see Known gaps)
```

## Dataset pipeline

Three stages per language, fully independent implementations (no shared code between Hindi and
Nepali by convention — see [`report/Report.md`](report/Report.md) for the full writeup):

1. `data_preprocessing/preprocess_{hindi,nepali}.py` — clean, normalize, floor.
2. `data_preprocessing/postprocess_{hindi,nepali}.py` — encoding repair, PII redaction,
   boilerplate stripping, wrong-script filtering, exact dedup (SHA-256, global).
3. `data_preprocessing/near_dedup_{hindi,nepali}.py` — MinHash+LSH near-dedup.

Output: `<lang>/dataset/final/*.jsonl`, one file per source.

### Corpus statistics (current, from `dataset/final/`)

| | Hindi | Nepali |
|---|---:|---:|
| Documents | 2,802,157 | 9,482,114 |
| Words | 496,787,790 | 495,136,094 |
| **Tokens** (10K Unigram, full corpus, not sampled) | **701,049,530** | **726,182,452** |
| Tokenizer fertility | 1.4112 | 1.4666 |
| Sources | 8 (wikipedia, wikisource, pib_hindi, jagran, bhaskar, gigalekh, indiccorp, iitb) | 10 (wikipedia, wikibooks, onlinekhabar, nepalnews, nepalpatra, deshsanchar, sangraha, indiccorp, nepali_text_corpus, iitb) |

Both languages clear the ~500M-token pretraining target.

### Manual vs. downloaded split

Sources built via custom scraping/collection code in this repo (`pib_hindi`, `jagran`, `bhaskar`,
`wikipedia`, `wikisource` for Hindi; `wikipedia`, `wikibooks`, `onlinekhabar`, `nepalnews`,
`nepalpatra`, `deshsanchar` for Nepali) vs. bulk public corpora imported as-is (`gigalekh`,
`indiccorp`, `iitb` for Hindi; `sangraha`, `indiccorp`, `nepali_text_corpus`, `iitb` for Nepali):

| | Hindi | Nepali |
|---|---:|---:|
| Manual/scraped tokens | 117,155,792 (16.7%) | 26,057,755 (3.6%) |
| Downloaded/bulk tokens | 583,893,738 (83.3%) | 700,124,697 (96.4%) |

**Known gap:** this is below the assignment's 20% manual-collection requirement for both
languages, and even more so if only the bespoke per-page scrapers (`pib_hindi`/`jagran`/`bhaskar`
for Hindi; the four news scrapers for Nepali) count as "manual" rather than dump-parsed
Wikipedia/Wikibooks. Closing this requires scaling up the existing scrapers and/or activating
`ocr_pipeline/` against real source PDFs — not yet done.

### Train / validation / test splits

Document-level, stratified per source, deterministic hash-based assignment (seeded, reproducible
via `dataset/splits/split_ids.json`), 98% / 1% / 1%:

| | Hindi | Nepali |
|---|---:|---:|
| Train docs | 2,746,476 | 9,292,425 |
| Val docs / words | 27,540 / 4,833,783 | 94,742 / 5,005,502 |
| Test docs / words | 28,141 / 4,926,351 | 94,947 / 4,937,980 |

Val and test are materialized directly (`<lang>/dataset/splits/{val,test}.jsonl`). Train is not
duplicated on disk — `split_ids.json` records exactly which (source, line-index) pairs belong to
each split, and train is defined as everything in `dataset/final/` not listed under val/test.

## Tokenizer

SentencePiece, `byte_fallback=True`, trained separately per language on
`<lang>/train/dataset/corpus.txt` (a stricter-filtered, English/URL-stripped corpus distinct from
the pretraining corpus — see `report/Report.md`). Unigram beat BPE consistently across both
languages at every shared vocab size; **10,000 vocab** chosen as the final size for both. Models
and vocab files: `<lang>/tokenizer/<lang>_unigram_10000.{model,vocab}`.

## Large artifacts (Google Drive)

Datasets, tokenized corpora, and other large binary artifacts are not committed to git.

- **Drive folder (datasets, tokenized corpora):** https://drive.google.com/drive/folders/1TMDi6dwRRbXGT1YDR4Edruh8nqgzgjJb?usp=drive_link

## Known gaps (Phase 1)

- Manual-collection percentage below the 20% requirement for both languages (see above).
- `report/Report.md` has more granular pipeline decisions and unfixed cleaning gaps (leftover
  MediaWiki markup, inline URLs, PIB Latin-script initials) — see that file for details.

## Reproduction

```bash
# from Assignment1/, using the project venv
myenv/bin/python data_preprocessing/preprocess_hindi.py
myenv/bin/python data_preprocessing/postprocess_hindi.py
myenv/bin/python data_preprocessing/near_dedup_hindi.py
myenv/bin/python data_preprocessing/build_tokenizer_corpus_hindi.py
myenv/bin/python data_preprocessing/train_tokenizer_hindi.py
myenv/bin/python data_preprocessing/eval_tokenizer_hindi.py
# same pattern with _nepali for Model L
```
