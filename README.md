# LMA Individual Project — Building and Analyzing Monolingual Transformer LMs

Two independent monolingual language models — **Hindi** (`hindi/`, Model H) and **Nepali**
(`nepali/`, Model L). Full pipeline writeup, decisions, and statistics:
[`report/Report.md`](report/Report.md).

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
```

### 3. Build and evaluate the tokenizer

```bash
myenv/bin/python data_preprocessing/build_tokenizer_corpus_hindi.py  # ~20M-word budgeted sample -> hindi/train/dataset/corpus.txt
myenv/bin/python data_preprocessing/train_tokenizer_hindi.py         # trains BPE + Unigram, multiple vocab sizes
myenv/bin/python data_preprocessing/eval_tokenizer_hindi.py          # fertility / compression per source
myenv/bin/python data_preprocessing/tokenizer_report_hindi.py        # token-frequency, examples, unknown-token stats
```

Final tokenizer: `hindi/tokenizer/hindi_unigram_10000.{model,vocab}`.

### 4. Regenerate the report figures

```bash
myenv/bin/python report/make_figures.py    # regenerates every chart in report/Report.md
```

### Known gap

Two outputs on disk currently have no generating script in the repo: **train/val/test split
assignment** (`<lang>/dataset/splits/`) and **Hindi's full-corpus token-stream binarization**
(`hindi/dataset/tokenized/`). Nepali's binarization script now exists
(`data_preprocessing/tokenize_dataset_nepali.py`); a Hindi equivalent and the split-generation
script for both languages still need to be (re)written before those two steps are reproducible
from code alone — see [`report/Report.md`](report/Report.md) for details.
