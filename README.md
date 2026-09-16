# LMA Individual Project — Building and Analyzing Monolingual Transformer LMs

Two independent monolingual language models — **Hindi** (`hindi/`, Model H) and **Nepali**
(`nepali/`, Model L). Full pipeline writeup, decisions, and statistics:
[`report/Report.md`](report/Report.md) (Phase 1), [`report/Phase2_Report.md`](report/Phase2_Report.md)
(Phase 2), [`report/Phase3_Report.md`](report/Phase3_Report.md) (Phase 3, final), and
[`report/Bonus_Ablation_Report.md`](report/Bonus_Ablation_Report.md) (optional bonus).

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
│   ├── logs/
│   └── (bonus ablation, Hindi only) model/transformer_hindi_nopos.py, train/train_hindi_nopos.py,
│       train/kaggle_train_hindi_nopos.ipynb, configs/*_nopos.json, eval/*_hindi_nopos.py,
│       eval/compare_positional_ablation_hindi.py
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
- **Drive folder (Phase 2 pretrained checkpoints — Model H & Model L `checkpoint.pt`):** https://drive.google.com/drive/u/0/folders/1Bhsjh5UeeqFafXt25KyMT5bbckCPSVJx
- **Drive folder (Phase 3 finetuned checkpoint — Model H reasoning `checkpoint.pt`):** https://drive.google.com/drive/u/0/folders/1VRnYNlykod2Es4-JoMkS3w9TKvB9RQYr
- **Drive folder (Phase 3 finetuned checkpoint — Model L reasoning `checkpoint.pt`):** https://drive.google.com/drive/u/0/folders/10H8kpVDFDS1hvd90h077DK-MLJEqORKS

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

### 7. Pretrain and evaluate the language models (Phase 2)

Full detail in [`report/Phase2_Report.md`](report/Phase2_Report.md) and the per-language READMEs
([`hindi/README.md`](hindi/README.md), [`nepali/README.md`](nepali/README.md)) — architecture,
Kaggle deployment notes, and checkpoint/resume design.

```bash
myenv/bin/python hindi/train/build_pretrain_bins_hindi.py    # leak-free train/val/test .bin splits from split_ids.json
myenv/bin/python hindi/train/train_hindi.py                  # pretraining loop (ran on Kaggle T4 for the full run)
myenv/bin/python hindi/eval/evaluate_lm_hindi.py             # perplexity / bits-per-byte
myenv/bin/python hindi/eval/generate_hindi.py                # BLEU / chrF / ROUGE-L, diversity diagnostics
myenv/bin/python hindi/eval/attention_analysis_hindi.py      # heatmaps, entropy, mean attention distance
```

Swap `hindi` for `nepali` for Model L — same steps, independent code/data throughout.

### 8. Finetune on synthetic reasoning tasks (Phase 3)

Full detail, results, and analysis in [`report/Phase3_Report.md`](report/Phase3_Report.md).

```bash
myenv/bin/python hindi/reasoning/generate_reasoning_hindi.py   # synthetic comparative/transitive dataset -> hindi/reasoning/dataset/
myenv/bin/python hindi/reasoning/prepare_reasoning_hindi.py    # tokenize + masked-loss binary format
myenv/bin/python hindi/reasoning/train_reasoning_hindi.py \
    --pretrained_ckpt hindi/train/checkpoints/checkpoint.pt    # finetune from the Phase 2 checkpoint; --max_steps 100 for Nepali (see report -- 1200 overfits)
myenv/bin/python hindi/reasoning/evaluate_reasoning_hindi.py \
    --checkpoint hindi/reasoning/checkpoints/checkpoint.pt --tag finetuned   # exact-match accuracy, pretrained vs. finetuned
myenv/bin/python hindi/reasoning/attention_compare_hindi.py    # pretrained-vs-finetuned attention heatmaps/entropy/distance
```

Swap `hindi` for `nepali` for Model L (own generator, own vocabulary, own checkpoint — independent
throughout). Note the Nepali run needs `--max_steps 100 --eval_interval 25 --checkpoint_interval 100`
(not the default 1200) — see `report/Phase3_Report.md` §3 for why.

### 9. Bonus (optional): no-positional-embedding ablation

Retrains Model H (Hindi) with positional embeddings removed entirely — same data, tokenizer,
architecture, and hyperparameters as the standard run, so the only variable is whether positional
information is injected at all. Full writeup in
[`report/Bonus_Ablation_Report.md`](report/Bonus_Ablation_Report.md).

```bash
myenv/bin/python hindi/train/train_hindi_nopos.py                     # same pretraining loop, transformer_hindi_nopos.py model (ran on Kaggle T4)
myenv/bin/python hindi/eval/evaluate_lm_hindi_nopos.py                # perplexity / bits-per-byte
myenv/bin/python hindi/eval/generate_hindi_nopos.py                   # BLEU / chrF / ROUGE-L, diversity diagnostics
myenv/bin/python hindi/eval/attention_analysis_hindi_nopos.py         # heatmaps, entropy, mean attention distance
myenv/bin/python hindi/eval/compare_positional_ablation_hindi.py      # side-by-side vs. the standard model -- run last
```

Kaggle notebook: [`hindi/train/kaggle_train_hindi_nopos.ipynb`](hindi/train/kaggle_train_hindi_nopos.ipynb)
(mirrors `kaggle_train_hindi.ipynb`; needs its own checkpoint dataset, e.g.
`lma-hindi-nopos-checkpoints`, kept separate from the standard model's).
