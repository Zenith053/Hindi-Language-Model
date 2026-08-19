# LMA Assignment 1 — Corpus Collection, Preprocessing & Tokenizer

Monolingual text collection, preprocessing, and tokenizer training for two
from-scratch language models — **Hindi** (`hindi/`) and **Nepali**
(`nepali/`) — built for pretraining. Maithili was the original second
language but was dropped per TA clarification in favor of Nepali (500M-word
target). Every preprocessing script for both languages now lives in one
place, [`data_preprocessing/`](data_preprocessing/) — collection/scraping
scripts stay under `hindi/scripts/` and `nepali/scripts/`. Hindi and Nepali
never share code, data, or output; every script is duplicated per language
by convention, including logging setup.

**Current totals: ~1.007B words** after the full clean → PII/encoding/
boilerplate → exact-dedup pipeline (~498.7M Hindi + ~508.2M Nepali,
`dataset/cleaned/`), **~991.9M words** after near-duplicate removal on top
of that (~496.8M Hindi + ~495.1M Nepali, `dataset/final/`). See
[Preprocessing](#preprocessing) for exactly what each stage does.

## Data collection

Every source falls into one of two buckets, kept in separate directories
per language:

- **`dataset/imported/`** — bulk corpora streamed from existing HuggingFace
  datasets (`datasets.load_dataset(..., streaming=True)`) rather than
  downloaded whole, stopping once a target word count is hit. One file per
  source, doc-per-line (or, for Hindi's IITB shard, `<DOC_START>`/
  `<DOC_END>`-marked multi-line documents).
- **`dataset/collected/`** — sources assembled one item at a time: web
  scrapes, Wikipedia/Wikisource/Wikibooks dumps.

### Hindi — `hindi/`

| Source | Type | Docs | Words (raw, as collected) |
|---|---|---:|---:|
| GigaLekh (`Polygl0t/gigalekh-v1`) | imported | 299,864 | 242,843,589 |
| IndicCorpV2 (`ai4bharat/IndicCorpV2`, `hin_Deva`) | imported | 2,139,820 | 122,944,427 |
| IITB IndicMonoDoc (`cfilt/IITB-IndicMonoDoc`, `hin` shard-0) | imported | 166,379 | 60,936,557 |
| Hindi Wikipedia (`hiwiki` dump) | collected | 141,528 | 50,287,571 |
| Hindi Wikisource (`hiwikisource` dump, ProofreadPage quality≥3) | collected | 74,982 | ~22.1M |
| PIB press releases (pib.gov.in, Hindi edition) | collected | 3,895 | 3,622,361 |
| Jagran (jagran.com) | collected | 500 | 240,008 |
| Dainik Bhaskar (bhaskar.com) | collected | 500 | 192,964 |
| **Total** | | **~2.83M** | **~503.2M words** |

Wikisource (`wikidump_hindi_wikisource.py`) is the newest addition:
proofread book-page text extracted from `hiwikisource`. Two things worth
noting from building it — (1) real content lives in MediaWiki namespace
`ns=250` ("पृष्ठ"/Page), not `ns=0` like Wikipedia; `ns=0` pages here are
empty transclusion stubs, confirmed by sampling 50,000 pages (96.6% were
`ns=250`). (2) `mwparserfromhell`'s `strip_code()` returns an empty string
for pages using nested typography templates (`{{c|{{xxx-larger|...}}}}`);
`unwrap_formatting_templates()` recursively inlines a fixed set of known
formatting templates before stripping, which cut the near-empty-page rate
from 7.5% to 2.9% on a 3,000-page sample. Only `pagequality level>=3`
(proofread or validated) pages are kept — 98,759 pages were skipped for
quality below that bar.

### Nepali — `nepali/`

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
| **Total** | | **~9.57M** | **~526.9M words** |

Nepali news sites were scraped generically via WordPress's
`/wp-json/wp/v2/posts` REST endpoint (`nepali_wp_scraper.py`) — every
candidate was verified to actually return real JSON (not an SPA shell)
before committing to a full scrape; several plausible-looking candidates
(ekantipur, ratopati, kathmandupost, bizmandu, and others) were rejected
this way. Per-page pagination was allowed to run to WordPress's own
~10,000-post anonymous-offset ceiling rather than an arbitrary cap.
IITB's Nepali import was deliberately trimmed from a full pull of
532,714,955 words (10 shards, 1,507,011 docs — `stats.json` keeps the
full-pull numbers alongside the trimmed ones) down to ~10M words, to keep
the imported total near the ~500M-word target given by the TA rather than
overshoot it by a wide margin. Nepali Wiktionary was evaluated and
explicitly skipped (not enough distinct content over Wiktionary's own
structured-data noise to be worth a dedicated extractor).

## Preprocessing

Lives in [`data_preprocessing/`](data_preprocessing/): `hindi_logging_setup.py`
/ `nepali_logging_setup.py`, then three stages per language, each reading
the previous stage's output.

**Stage 1 — clean & normalize** (`preprocess_hindi.py` / `preprocess_nepali.py`):
NFC-normalize, strip HTML remnants/control chars, collapse whitespace,
drop documents that are too short (<8 chars or <3 words) or not
majority-Devanagari (<50%). **No dedup at this stage** — see the callout
below on why that changed. Output: `dataset/preprocessed_partial/` (Hindi)
/ `dataset/preprocessed/` (Nepali).

**Stage 2 — PII, encoding, boilerplate, and the corpus's only exact-dedup
pass** (`postprocess_hindi.py` / `postprocess_nepali.py`), in order:

1. `ftfy`-based encoding repair (drops a doc only if corruption is
   unrecoverable — >1% replacement characters after repair). Caught a real
   bug: a PIB URL fragment `reg=48&lang=2` was coming through as
   `reg=48®=2` (`&` mis-decoded as `®`).
2. Regex redaction of emails/phone numbers (`[EMAIL]`/`[PHONE]`
   placeholders) — Indian (Hindi) and Indian+Nepali (`+977`/`+91`) phone
   patterns.
3. **Repeated-line stripping**: digit-normalized line-frequency count
   catches a per-document running header/footer (page numbers etc.)
   appearing ≥3 times.
4. Source-specific boilerplate — PIB's release-ID footer, the
   language-editions list, `***` separators, and the officer-initials
   line (Devanagari pattern only — a Latin-script variant like `AK/AP`
   was found afterward via manual inspection and is a known residual
   gap, not yet fixed in this stage); Jagran/Bhaskar's/Onlinekhabar's
   "यह भी पढ़ें"/"यो पनि पढ्नुहोस" related-link lines; Wikipedia/
   Wikisource/Wikibooks' `श्रेणी:` category lines and empty trailing
   सन्दर्भ sections; Nepalpatra's daily-horoscope Sanskrit invocation
   block; Deshsanchar's photo-caption/wire-attribution stamps. Every rule
   is grounded in an actual pattern found by sampling real output, not
   guessed. A separate, still-unfixed gap: Hindi Wikipedia carries ~27K
   lines of leftover MediaWiki image markup (`right|thumb|200px|<caption>`
   — the `[[File:...]]` wrapper gets stripped during extraction but the
   pipe-separated positional params don't), found by grepping the cleaned
   corpus for `thumb|`.
5. Wrong-script *segment* filtering — a per-line (not whole-document)
   Devanagari-majority check (≥30% over ≥6 chars) that drops individual
   stray English/foreign lines without discarding an otherwise-fine
   document.
6. Re-applies stage 1's length/script floor, since stripping can push a
   doc below it, then **hashes and exact-dedups** (SHA-256, global across
   all sources for that language, collected sources processed before
   imported ones so a cross-source duplicate keeps the collected copy).

Output: `dataset/cleaned/` (both languages).

> **Why dedup only happens once, here, not in stage 1 too**: an earlier
> version of this pipeline deduped in both stages. That's not wrong, but
> it's redundant — the whole pipeline is deterministic, so anything a
> stage-1 dedup pass catches, this stage's dedup would catch too (equal
> inputs stay equal through identical transforms). Stage 1's dedup added
> no correctness value on its own; its only effect was skipping stage 2's
> per-doc cost (ftfy, several regexes) for documents that were already
> exact duplicates pre-cleaning. Hashing only here, after all cleaning, is
> strictly better: it catches everything a pre-cleaning hash would, *plus*
> documents that only became identical *because of* stripping (e.g. two
> PIB releases differing only in their release-ID footer) — which a
> pre-cleaning hash can never catch.

**Stage 3 — near-duplicate removal** (`near_dedup_hindi.py` /
`near_dedup_nepali.py`): MinHash + LSH on top of stage 2's output, catching
paraphrased/lightly-edited copies exact-dedup can't (a wire-service piece
picked up by two outlets with a tweaked opening line, etc.). 5-word
shingles, Jaccard threshold 0.6. Only documents with ≥50 words go through
MinHash — bulk-import sources are dominated by short line-per-document
fragments (IndicCorpV2/Sangraha-style, median ~9 words), and 5-word-shingle
Jaccard on a 9-word fragment is close to meaningless; docs under the floor
are already exact-deduped and pass through unchanged. `num_perm=64` for
Hindi; **`num_perm=32` for Nepali** — a live Nepali run at 64 was killed
after RSS hit 5.5GB with the machine's 14GB RAM nearly exhausted (Nepali's
eligible pool is ~2.5M docs vs Hindi's ~1.5M), so it was halved and
restarted cleanly. The base per-shingle hash was also switched from
datasketch's default SHA-1 to `xxhash`, and `MinHash.update()` calls were
batched into `update_batch()` — profiling showed the per-call numpy
permutation step, not the hash function itself, dominated cost; batching
gave a measured ~16.5x speedup on real documents. Output: `dataset/final/`.

**Final totals:**

| Stage | Hindi docs | Hindi words | Nepali docs | Nepali words |
|---|---:|---:|---:|---:|
| `cleaned/` (exact-dedup) | 2,810,654 | 498,703,670 | 9,564,597 | 508,234,210 |
| `final/` (+ near-dedup) | 2,802,157 | 496,787,790 | 9,482,114 | 495,136,094 |

Near-dedup removed 8,497 Hindi docs (0.38% of words) and 82,483 Nepali docs
— notably, `nepalpatra` lost 12.7% of its docs (templated horoscope
content) and `nepali_text_corpus` lost 5.3% (genuine duplication in that
bulk import), both well above every other source's rate.

#### Note: code/data provenance for `cleaned/`/`final/`

The dedup-only-in-stage-2 design above is the **current** code, but
`cleaned/` and `final/` on disk were generated by the **older**
two-pass-dedup version of `preprocess_*.py`/`postprocess_*.py`, before
stage-1's dedup was removed as redundant. Regenerating under the current
code was considered and explicitly decided against: a deterministic
pipeline means a single final dedup pass produces the identical kept-set
a double-dedup-pass would, so re-running would only reproduce data
already equivalent to what's on disk — not worth the compute.

## Tokenizer

Lives in `data_preprocessing/{build_tokenizer_corpus,train_tokenizer,eval_tokenizer}_{hindi,nepali}.py`.

**Why a separate tokenizer corpus at all**: the LM *pretraining* corpus
(`dataset/final/`) deliberately keeps its natural code-mixed English as-is
— measured at ~2.4% of words, and it reflects real Hindi/Nepali usage
rather than being noise. But SentencePiece's vocabulary should be almost
entirely Devanagari — training it on English-free data means none of its
merge budget is wasted on English subwords. `byte_fallback=True` at
training time is what reconciles the two: the tokenizer still handles the
pretraining corpus's residual English losslessly (falls back to raw
bytes) without ever needing English in its own vocabulary.

**Building the corpus** (`build_tokenizer_corpus_hindi.py`) — went through
several iterations, each correcting a real problem found by inspecting
actual output rather than trusting the method in the abstract:

1. First pass stripped individual English *tokens* out of otherwise-Hindi
   lines, keeping the rest — reasonable in the abstract, but manual
   inspection showed it also stripped **pure-digit tokens** (`28` in
   "28 राज्य") since the original regex didn't require a Latin *letter* to
   be present, silently deleting numerals. Fixed, then further corrected
   per instruction to drop the **entire line** when it contains English,
   not just the offending token — safe here specifically because this
   corpus only draws from multi-paragraph collected sources, so dropping
   one line costs a paragraph, not a whole document (the opposite of the
   pretraining-corpus case, where bulk-import sources store one document
   per line and whole-line dropping was measured to cost ~24% of words).
2. PIB-specific cleanup, on inspection: every PIB document opens with a
   boilerplate header block (`<ministry name>\n\n<headline>\nप्रविष्टि
   तिथि:\n\n<body>`, or a shorter variant without the ministry-name line —
   the actual entry-date value appears to have been lost upstream, leaving
   a useless empty-value label). Stripped by keeping everything from the
   corpus's 2nd `\n\n` split onward. Also strips officer-initials-only
   lines, Devanagari (`एसजी/एसकेजे`) or Latin (`AK/AP`, found by grepping
   the raw source — 55 hits).
3. First full corpus (~10M words, PIB/Wikipedia/Wikisource/Jagran/Bhaskar
   only, PIB deliberately over-weighted to ~32% of it) was evaluated and
   found to generalize poorly — see the eval results below. **Expanded to
   ~20M words across all 8 sources** (`gigalekh`/`indiccorp`/`iitb`
   included this time too), with the existing ~2M-word PIB corpus kept
   exactly as-is (it was singled out as good, cleanly-curated data) and
   the remaining ~18M sampled from the other 7 sources, weighted by
   **√(source size)** rather than linear-proportional — gigalekh/indiccorp
   alone are large enough that proportional sampling would have
   reproduced the same narrow-domain problem this expansion was meant to
   fix. Final composition: **20,003,372 words** (pib_hindi 10.0%,
   gigalekh 29.9%, indiccorp 21.3%, iitb 14.9%, wikipedia 13.2%,
   wikisource 9.0%, jagran 1.0%, bhaskar 0.8%).

**Training** (`train_tokenizer_hindi.py`): SentencePiece, `model_type=bpe`,
`byte_fallback=True`, `character_coverage=0.9995` (SentencePiece's own
recommendation for large-character-inventory scripts like Devanagari, vs.
1.0 for small alphabets), `normalization_rule_name="identity"` (the corpus
is already NFC-normalized by the preprocessing pipeline; SentencePiece's
default `nmt_nfkc` would silently re-normalize on top of that). Trained at
5 vocab sizes on the identical 20M-word corpus for a fair comparison:

**Evaluation** (`eval_tokenizer_hindi.py`): fertility (tokens/word) and
compression (chars/token) measured on 2,000-doc samples from *every*
source in `dataset/final/`, split into "trained-on" (pib_hindi) vs.
"held-out" (the other 7) — the gap between those two numbers is the real
measure of whether the tokenizer generalizes or overfits to PIB's
government-announcement register.

| Vocab | Trained-on fertility | Held-out fertility | Domain gap | Held-out chars/tok |
|---:|---:|---:|---:|---:|
| 10,000 | 1.471 | 1.490 | 1.3% | 3.524 |
| 15,000 | 1.383 | 1.418 | 2.5% | 3.704 |
| 20,000 | 1.338 | 1.376 | 2.8% | 3.816 |
| 40,000 | 1.270 | 1.307 | 2.9% | 4.017 |
| 60,000 | 1.247 | 1.281 | 2.7% | 4.100 |

For comparison, the first (PIB-only, ~10M-word, 10K-vocab) corpus scored
1.389 trained-on vs. 1.671 held-out — a **20.3% domain gap**. Diversifying
the corpus brought that down to 1.3–2.9% across every vocab size tried.
Fertility/compression both improve monotonically with vocab size but with
clear diminishing returns (10K→20K gains 0.114 fertility; 20K→60K, three
times the vocab, only gains another 0.095) — 20K-40K looks like the
practical sweet spot against embedding-table cost, though no downstream
LM-loss comparison has been run to confirm that.

Outputs: `hindi/tokenizer/hindi_bpe_<vocab_size>.model` + `.vocab` (5
sizes: 10000/15000/20000/40000/60000) + `hindi_bpe_<vocab_size>_eval.json`
per-source detail.

### Nepali tokenizer

Same overall approach as Hindi, applied directly with the lesson already
learned — no single-source-first attempt this time, straight to all 10
sources. `build_tokenizer_corpus_nepali.py` additionally applies a
**strict quality floor** on top of the standard English-line-drop:
`MIN_WORDS` 3→30, `MIN_CHARS` 8→100, `DEVANAGARI_MIN_RATIO` 0.5→0.75. That
last number was originally going to be 0.9 per instruction, but measured
against real >=30-word Nepali Wikipedia docs first: genuine, fully-Nepali
prose only averages a 0.821 Devanagari-character ratio (max 0.862) once
spaces/punctuation count against the denominator (they aren't Devanagari
characters) — 0.9 would have rejected nearly all real content, so it was
recalibrated to 0.75 before running at scale. Sources weighted by
√(source size) against a 20M-word target, same rationale as Hindi's
expansion (sangraha/indiccorp/nepali_text_corpus are large enough that
proportional sampling would dominate the mix). Every source hit its
budget in full: **20,008,991 words**, 220,791 docs (sangraha 5.68M,
indiccorp 4.75M, nepali_text_corpus 4.74M, iitb 1.22M, wikipedia 1.02M,
onlinekhabar 0.78M, nepalnews 0.68M, nepalpatra 0.60M, wikibooks 0.28M,
deshsanchar 0.26M).

Trained the same 5 BPE vocab sizes, evaluated the same way (per-source
fertility/compression on `dataset/final/` samples) — no trained-on/
held-out split reported here since the corpus was diversified from the
start, so there's no narrow single-source baseline to compare against the
way Hindi's PIB-only history gave one:

| Vocab | Fertility (overall) | Chars/token |
|---:|---:|---:|
| 10,000 | 1.612 | 4.074 |
| 15,000 | 1.514 | 4.339 |
| 20,000 | 1.456 | 4.511 |
| 40,000 | 1.353 | 4.855 |
| 60,000 | 1.310 | 5.013 |

Same monotonic-with-diminishing-returns shape as Hindi, running somewhat
higher fertility at matching vocab sizes (e.g. 1.612 vs. Hindi's 1.490
held-out at 10K) — plausible given ~74% of Nepali's corpus is the
strict-filtered bulk imports rather than curated prose.

### BPE vs. Unigram

SentencePiece supports two algorithms; everything above used `bpe` (the
common choice for GPT/LLaMA-style from-scratch LMs). Trained `unigram` at
10K/15K/20K for both languages on the identical corpora for a direct
comparison — **not** at 40K/60K, since the TA flagged larger vocab sizes
as out of scope for this assignment.

**Hindi** (held-out fertility/chars-per-token):

| Vocab | BPE fertility | Unigram fertility | BPE chars/tok | Unigram chars/tok |
|---:|---:|---:|---:|---:|
| 10K | 1.490 | **1.465** | 3.524 | **3.583** |
| 15K | 1.418 | **1.400** | 3.704 | **3.751** |
| 20K | 1.376 | **1.364** | 3.816 | **3.850** |

**Nepali** (overall fertility/chars-per-token):

| Vocab | BPE fertility | Unigram fertility | BPE chars/tok | Unigram chars/tok |
|---:|---:|---:|---:|---:|
| 10K | 1.612 | **1.587** | 4.074 | **4.139** |
| 15K | 1.514 | **1.495** | 4.339 | **4.393** |
| 20K | 1.456 | **1.444** | 4.511 | **4.549** |

**Unigram wins every comparison point** — both metrics, both languages,
all 3 sizes (12/12). The margin is modest (~1-2% better fertility, ~1-1.5%
better compression) but completely consistent, matching the general claim
that Unigram suits morphologically rich languages like Hindi/Nepali
slightly better than greedy BPE merges. Not a dramatic difference the way
the corpus-diversification fix was, but a real and repeatable one across
every vocab size the TA has approved.

Outputs: `{hindi,nepali}/tokenizer/{hindi,nepali}_{bpe,unigram}_<vocab_size>.model`
+ `.vocab` + `_eval.json` per size/algorithm.

### Full-corpus rebuild — strict filtering + link removal, both languages

`corpus.txt` for both languages was rebuilt a final time, superseding the
~20M-word budgeted samples described above. Two things changed:

1. **No sampling** — every document in every source of `dataset/final/`
   is now read in full and either kept or dropped by the filter, rather
   than capping each source to a computed word budget. Per instruction to
   use *all* processed data available, not a curated subset.
2. **The strict floor now applies to both languages identically**
   (`MIN_WORDS=30`, `MIN_CHARS=100`, `DEVANAGARI_MIN_RATIO=0.75`) — Hindi
   previously used the pipeline's looser standard floor (8/3/0.5) while
   only Nepali got the strict one; both now match.
3. **Explicit NFC normalization** added per-document (`unicodedata.normalize`),
   defensive on top of the pipeline's own upstream normalization.
4. **Actual link removal**, not just the bare-URL-only-line rule
   `postprocess_hindi.py` already had — every `https?://\S+` match is
   deleted outright (not replaced with a placeholder, unlike PII redaction
   in the pretraining corpus — this corpus's whole purpose is having
   nothing non-Devanagari in it). This is where the inline-URL gap found
   earlier (URLs cited mid-sentence, not on their own line — 235/20K
   sampled pib_hindi docs, 37/20K wikipedia, etc.) finally gets handled,
   though **only for this tokenizer corpus** — `postprocess_hindi.py`
   itself (and therefore `dataset/cleaned/`/`dataset/final/`, the actual
   pretraining corpus) still doesn't strip inline URLs; see Not yet done.

PIB's header/initials-strip (Hindi only) is unchanged from the earlier
version. Final results:

**Hindi** — 1,598,724 docs, **314,078,461 words** (down from `final/`'s
496.8M — the strict floor/link/English filtering keeps ~63%):

| Source | Docs | Words | URLs removed |
|---|---:|---:|---:|
| wikipedia | 89,658 | 35,768,025 | 440 |
| wikisource | 70,623 | 20,951,534 | 2 |
| pib_hindi | 3,522 | 2,701,590 | 302 |
| jagran | 473 | 202,310 | 1 |
| bhaskar | 488 | 166,949 | 0 |
| gigalekh | 200,676 | 121,165,145 | 616 |
| indiccorp | 1,107,717 | 87,428,400 | 1,315 |
| iitb | 125,567 | 45,694,508 | 0 |

**Nepali** — 4,833,083 docs, **395,504,609 words** (down from `final/`'s
495.1M — keeps ~80%):

| Source | Docs | Words | URLs removed |
|---|---:|---:|---:|
| wikipedia | 23,376 | 5,883,367 | 53 |
| wikibooks | 171 | 424,952 | 0 |
| onlinekhabar | 9,910 | 3,689,841 | 2 |
| nepalnews | 9,704 | 2,766,623 | 3 |
| nepalpatra | 8,852 | 2,193,716 | 2 |
| deshsanchar | 1,691 | 391,584 | 0 |
| sangraha | 2,559,745 | 142,315,518 | 849 |
| indiccorp | 1,657,005 | 93,740,024 | 340 |
| nepali_text_corpus | 533,170 | 136,284,836 | 0 |
| iitb | 29,459 | 7,814,148 | 0 |

Combined: 709.6M words, 6,431,807 docs across both `corpus.txt` files.
This is now far more than a tokenizer needs even at 60K vocab (~20-25M
words is the practical floor per the earlier rule-of-thumb calculation) —
if training directly on the full file is undesirable, SentencePiece's own
`input_sentence_size`/`shuffle_input_sentence` options are the right lever
to subsample at training time rather than pre-shrinking the file.

**Important distinction, worth restating**: none of this — the strict
floor, the link removal, the English-line drop — touches the actual LM
*pretraining* corpus (`dataset/final/`). That corpus deliberately keeps
its natural code-mixed English and inline URLs, since real Hindi/Nepali
text is written that way and the model needs exposure to that pattern to
handle it at inference (see the "should the LM be English-free too"
discussion — concluded no: a from-scratch monolingual LM still needs
representative training data, not an artificially purified subset, or it
mismatches any realistic held-out evaluation text and leaves
`byte_fallback=True` without any training signal to make use of).

## Decisions made

- **Final tokenizer: Unigram, 10,000 vocab**, for both languages. Unigram
  won 12/12 fertility/compression points across both languages and all 3
  shared vocab sizes tried (per the comparison above); 10K was picked as
  the vocab size within the TA's approved range (10K/15K/20K). Models:
  `hindi/tokenizer/hindi_unigram_10000.model`,
  `nepali/tokenizer/nepali_unigram_10000.model` (already trained/evaluated
  above — no retraining needed, this just confirms which of the existing
  models is final).
- **Not fixing** the Latin-script PIB-officer-initials gap, the Wikipedia
  image-markup leftover, or inline-URL removal in `postprocess_hindi.py`
  itself — decided not worth doing. They remain fixed only in the
  tokenizer-corpus builders (`build_tokenizer_corpus_*.py`); the actual
  pretraining corpus (`dataset/cleaned/`/`dataset/final/`) keeps them as
  a known, accepted residual gap.
- **Skipping** a downstream LM-loss/perplexity comparison across
  tokenizer vocab sizes/algorithms — the fertility/compression numbers
  already gathered are being treated as sufficient for the tokenizer
  decision, not just a proxy pending further validation.

## Not yet done

Nothing outstanding. Regenerating `cleaned/`/`final/` under the current
single-dedup-pass pipeline code was considered and explicitly decided
against — stage-1 dedup was proven redundant (a deterministic pipeline
means an equal-inputs-in gives equal-inputs-out, so a single final dedup
pass produces the identical kept-set a double-dedup-pass would), so
re-running would only reproduce data already equivalent to what's on
disk.
