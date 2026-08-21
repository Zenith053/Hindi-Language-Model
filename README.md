# LMA Individual Project — Building and Analyzing Monolingual Transformer LMs

Two independent monolingual language models — **Hindi** (`hindi/`, Model H) and **Nepali**
(`nepali/`, Model L). Full pipeline writeup, decisions, and statistics:
[`report/Report.md`](report/Report.md).

## Repository layout

```
Assignment1/
├── data_preprocessing/            # shared-shape, independently-implemented dataset pipeline (both languages)
│   ├── preprocess_{hindi,nepali}.py       # clean & normalize
│   ├── postprocess_{hindi,nepali}.py      # PII/boilerplate/exact-dedup
│   ├── near_dedup_{hindi,nepali}.py       # MinHash+LSH near-dedup
│   ├── remove_profanity_hindi.py          # drops docs matching profanity.txt (Hindi only)
│   ├── text_cleanup_hindi.py              # strips markup/URL/symbol-run artifacts (Hindi only)
│   ├── profanity.txt                      # curated wordlist used by remove_profanity_hindi.py
│   ├── make_splits_{hindi,nepali}.py      # train/val/test split assignment
│   └── {hindi,nepali}_logging_setup.py
│
├── hindi/                         # Model H
│   ├── scripts/                   # collection: dump processors, HF importers, web scrapers
│   ├── dataset/
│   │   ├── collected/  imported/  cleaned/  final/   # pipeline stages, in order
│   │   ├── splits/                # split_ids.json, split_manifest.json, val.jsonl, test.jsonl
│   │   └── tokenized/             # hindi_unigram_10000.{bin,offsets.npy,manifest.json}
│   ├── train/dataset/             # tokenizer-training corpus.txt (~20M-word budgeted sample)
│   ├── tokenizer/
│   │   ├── *.{model,vocab}        # trained SentencePiece models (BPE & Unigram, multiple vocab sizes)
│   │   ├── *_eval.json            # per-model fertility/compression eval
│   │   ├── *_freq_report.json     # token-frequency/examples/unknown-token stats
│   │   └── scripts/               # build_tokenizer_corpus, train_tokenizer, eval_tokenizer,
│   │                               # tokenizer_report, tokenize_dataset (all _hindi)
│   └── logs/
│
├── nepali/                        # Model L — same shape as hindi/ (scripts/, dataset/, train/, tokenizer/, logs/)
│
├── report/
│   ├── Report.md                  # full pipeline writeup, decisions, statistics
│   ├── make_figures.py            # regenerates every chart in Report.md
│   └── figures/
│
└── ocr_pipeline/                  # OCR extraction tooling, not currently wired into the corpora
```

## Large artifacts (Google Drive)

Datasets, tokenized corpora, and other large binary artifacts are not committed to git.

- **Drive folder (datasets, tokenized corpora):** https://drive.google.com/drive/folders/1TMDi6dwRRbXGT1YDR4Edruh8nqgzgjJb?usp=drive_link

## Reproduction

Everything below runs from `Assignment1/`, using the project virtual environment at `myenv/`.
Every step is duplicated per language — swap `_hindi` for `_nepali` (or `hindi/` for `nepali/`) to
run the Nepali side; the two never share code, data, or output.

### 0. Set up the environment

```bash
python3 -m venv myenv
myenv/bin/pip install requests beautifulsoup4 trafilatura ftfy datasketch xxhash \
    sentencepiece datasets mwparserfromhell numpy matplotlib
```

### 1. Collect the data

Each source has its own collection script under `hindi/scripts/` / `nepali/scripts/` — dump
processors (`wikidump_hindi.py`, `wikidump_hindi_wikisource.py`, `wikidump_nepali.py`,
`wikidump_nepali_wikibooks.py`), HuggingFace importers (`import_*.py`), and web scrapers
(`hindi_scraper.py`, `pib_scraper.py`, `nepali_wp_scraper.py`, `kantipur_scraper.py`,
`gorkhapatra_scraper.py`). Example:

```bash
myenv/bin/python hindi/scripts/hindi_scraper.py --config sources.json --out hindi/dataset/collected/WebScrape
```

Output: `<lang>/dataset/collected/` (scraped/dumps) and `<lang>/dataset/imported/` (bulk pulls).

### 2. Clean, dedup, and finalize the corpus

```bash
myenv/bin/python data_preprocessing/preprocess_hindi.py    # normalize/floor    -> dataset/preprocessed_partial/
myenv/bin/python data_preprocessing/postprocess_hindi.py   # PII/boilerplate/exact-dedup -> dataset/cleaned/
myenv/bin/python data_preprocessing/near_dedup_hindi.py    # MinHash+LSH near-dedup      -> dataset/final/
myenv/bin/python data_preprocessing/remove_profanity_hindi.py  # drops docs matching profanity.txt (Hindi only) -> dataset/final/
myenv/bin/python data_preprocessing/text_cleanup_hindi.py      # strips markup/URL/symbol-run artifacts (Hindi only) -> dataset/final/
```

### 3. Assign train / val / test splits

```bash
myenv/bin/python data_preprocessing/make_splits_hindi.py   # deterministic hash-based, 98/1/1 -> hindi/dataset/splits/
```

### 4. Build and evaluate the tokenizer

```bash
myenv/bin/python hindi/tokenizer/scripts/build_tokenizer_corpus_hindi.py  # ~20M-word budgeted sample -> hindi/train/dataset/corpus.txt
myenv/bin/python hindi/tokenizer/scripts/train_tokenizer_hindi.py         # trains BPE + Unigram, multiple vocab sizes
myenv/bin/python hindi/tokenizer/scripts/eval_tokenizer_hindi.py          # fertility / compression per source
myenv/bin/python hindi/tokenizer/scripts/tokenizer_report_hindi.py        # token-frequency, examples, unknown-token stats
```

Final tokenizer: `hindi/tokenizer/hindi_unigram_10000.{model,vocab}`.

### 5. Binarize the pretraining corpus

```bash
myenv/bin/python hindi/tokenizer/scripts/tokenize_dataset_hindi.py   # full-corpus token stream -> hindi/dataset/tokenized/
```

### 6. Regenerate the report figures

```bash
myenv/bin/python report/make_figures.py    # regenerates every chart in report/Report.md
```
