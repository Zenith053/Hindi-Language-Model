# LMA Assignment 1 — Corpus Collection & Preprocessing

Monolingual text collection and preprocessing for two from-scratch language
models — Hindi (`hindi/`) and Maithili (`maithili/`) — built for
pretraining. Each language has its own self-contained pipeline (`dataset/`,
`scripts/`, `logs/`) but both follow the same overall approach, described
below. The Maithili side also has its own
[`maithili/README.md`](maithili/README.md), which is a much more detailed
per-source *collection* log (including the overlap-check methodology used
to decide which news sites were worth scraping) but predates several
sources added since (see the Maithili table below); this file is the place
to look for current totals and covers preprocessing, which that file
doesn't.

**Current totals: ~529.4M words collected raw** (~481.1M Hindi + ~48.4M
Maithili, after excluding the archive.org dictionary/glossary works —
see the Maithili table) **→ ~515.4M words after preprocessing** (~476.6M
Hindi + ~38.8M Maithili). See [Preprocessing](#preprocessing) below for
what changes between those two numbers and why.

## Data collection

Every source falls into one of two buckets, kept in separate directories
per language:

- **`dataset/imported/`** — bulk corpora pulled from existing HuggingFace
  datasets, streamed rather than downloaded whole wherever the source is
  large enough that a full download isn't necessary (e.g. GigaLekh is
  ~90B tokens total; only a slice was ever pulled). One file per source,
  doc-per-line.
- **`dataset/collected/`** — sources assembled one item at a time: web
  scrapes, a Wikipedia dump, archive.org books. Each document is kept as
  its own file/record rather than concatenated, since that's how it was
  actually gathered.

### Processes implemented

1. **Streaming imports from HuggingFace** (`import_*.py` scripts) —
   `datasets.load_dataset(..., streaming=True)` so multi-GB/TB source
   datasets never have to be downloaded in full; a run stops once a
   target byte/word count is hit. Used for IndicCorpV2, Sangraha (Maithili
   only), GigaLekh (Hindi only), and IITB IndicMonoDoc.
2. **Wikipedia dump extraction** (`wikidump_hindi.py`) — downloads the
   `hiwiki` XML dump straight from `dumps.wikimedia.org` and streams it
   through `xml.etree.ElementTree.iterparse` + `mwparserfromhell`
   (wikitext → plaintext) rather than using an external extractor like
   `wikiextractor`, so the decompressed dump is never held on disk or in
   memory as a whole. Refs/tables/galleries/math and File:/Image:/
   Category: links are stripped before `strip_code()` so citation/caption
   markup doesn't leak into running prose.
3. **Resumable web scraping** (`hindi_scraper.py`, `pib_scraper.py`, and
   the Maithili `scrape_*.py`/`wp_scraper.py` scripts) — robots.txt +
   sitemap discovery where a site supports it (Jagran, Bhaskar), reverse-
   engineered site-specific discovery where it doesn't (PIB's ASP.NET
   WebForms postback listing; WordPress `/wp/v2/posts` for the Maithili
   news sites). Every scraper shares the same conventions: `trafilatura`
   for boilerplate-free extraction, NFC Unicode normalization, a
   script-majority filter (rejects pages that aren't majority-Devanagari
   or are too short), SHA-256 content-hash dedup, and a `done_urls`/
   `done_titles` checkpoint file so an interrupted run resumes instead of
   re-fetching.
4. **archive.org book collection** (Maithili, `import_archive.py`) —
   downloads pre-OCR'd `_djvu.txt` for every book under
   `archive.org/details/maithili-books`, excluding dictionary/glossary
   works by keyword match (bad signal for language modeling even though
   some are large files).
5. **Wayback Machine recovery** (Maithili, `navmithila_archive.py`) — a
   dead news blog pulled back via the CDX Server API, cross-checked
   against listing pages crawled directly so posts that were never
   independently captured by Wayback's own crawler still get found.
6. **MinHash + 5-gram overlap checking** (Maithili,
   `check_source_overlap.py`) — before committing to a full scrape,
   candidate news sites were sample-checked for redundancy against
   IndicCorpV2 (MinHash/LSH near-duplicate segments + 5-gram containment,
   every match spot-verified by hand). This is what decided esamaad.com
   wasn't worth scraping at all, and why maithilijindabaad.com was scraped
   from 2024-09 onward only instead of its full history. See
   [`maithili/README.md` §7](maithili/README.md) for the full writeup,
   including a date-window measurement bug that was caught and fixed
   mid-check.
7. **Layout-aware OCR pipeline** (`ocr_pipeline/`) — a shared, not-yet-
   used-in-the-totals-below tool for scanned sources: layout detection
   runs *before* OCR (via `surya-ocr`), so a multi-column newspaper page
   is cropped into its individual regions and each region is OCR'd on its
   own, rather than OCR'ing the full page as one raster scan and risking
   text from different columns interleaving.
8. **Shared infra** — `logging_setup.py` (`get_logger("script")`) writes
   every script's progress to a single persistent `logs/<lang>.log` and
   mirrors to the terminal; every script anchors its output paths to its
   own file location so it can be run from any working directory.

All word counts below are whitespace-token counts (`str.split()`),
computed by reading each source with the exact same per-source reader
`preprocess_{hindi,maithili}.py` use, so "docs" here means actual logical
documents, not raw lines — the previous version of this table reported
IITB Hindi's *raw line count* (1,374,397) as its doc count; the real
figure, matching its `<DOC_START>`/`<DOC_END>` markers, is 166,379.

## Hindi — `hindi/`

| Source | Type | Docs | Words (raw, as collected) |
|---|---|---:|---:|
| GigaLekh (`Polygl0t/gigalekh-v1`) | imported | 299,864 | 242,843,589 |
| IndicCorpV2 (`ai4bharat/IndicCorpV2`, split `hin_Deva`) | imported | 2,139,820 | 122,944,427 |
| IITB IndicMonoDoc (`cfilt/IITB-IndicMonoDoc`, `hin` shard-0) | imported | 166,379 | 60,936,557 |
| Hindi Wikipedia (`hiwiki` dump) | collected | 141,528 | 50,287,571 |
| PIB press releases (pib.gov.in, Hindi edition) | collected | 3,895 | 3,622,361 |
| Jagran (jagran.com) | collected | 500 | 240,008 |
| Dainik Bhaskar (bhaskar.com) | collected | 500 | 192,964 |
| **Total** | | **2,752,486** | **~481.1M words** |

Notes/caveats specific to this table:

- **GigaLekh** was configured to collect ~500M words (525M with a 5%
  buffer) but the run stopped at ~242.8M — it was collected via Colab
  (per the script's own docstring, since this sandbox can't reach
  `huggingface.co`), and the run's `collection_log.csv` was committed
  empty, so there's no surviving record of why it stopped short.
- **IITB IndicMonoDoc** — only `shard-0` was collected (the Maithili side
  pulled all 5 shards via a dedicated script,
  [`import_iitb_maithili.py`](maithili/scripts/import_iitb_maithili.py)).
  The committed file is named `shard-0(1).txt` — the `(1)` suffix is a
  browser's duplicate-download naming artifact, indicating this one was
  fetched manually rather than through a committed script.
- **PIB**: the site's own archive goes back to 2017 (~105K releases
  total, confirmed by walking the month-by-month listing), but this
  collection run capped discovery to the 5,000 most recent releases
  (~May 2025 – Aug 2026); 3,895 of the 4,701 attempted URLs survived
  extraction, hashing, and the Devanagari-majority filter.
- **Jagran / Dainik Bhaskar**: 500 articles each, and every discovered
  URL was successfully extracted and saved for both — the yield here was
  capped by the run's URL limit, not by extraction failures.

## Maithili — `maithili/`

`maithili/README.md`'s own totals table stops at 7 sources (~31.1M words)
— everything below the line was collected after that file was last
updated. Several of these (esamaad, the maithilijindabaad pre-2022
archive, the archive.org dictionary/glossary works) were sources that
`maithili/README.md` documents as deliberately *skipped* at the time
(§7/§4) — each one's own scrape script now explicitly notes that call was
later overridden in favor of collecting everything and pushing the
redundancy/quality judgment to preprocessing instead of collection time
(see [Preprocessing](#preprocessing)).

| Source | Type | Docs | Words (raw, as collected) |
|---|---|---:|---:|
| IndicCorpV2 (`ai4bharat/IndicCorpV2`, split `mai_Deva`) | imported | 455,775 | 13,781,673 |
| Sangraha (`ai4bharat/sangraha`, config `verified`, split `mai`) | imported | 233,214 | 9,155,372 |
| IITB IndicMonoDoc (`cfilt/IITB-IndicMonoDoc`, all 5 `mai` shards) | imported | 84,622 | 1,476,080 |
| archive.org books, prose (`archive.org/details/maithili-books`) | collected | 103 | 3,759,802 |
| Videha issues 01–371 (archive.org, Devanagari-filtered) | collected | 274 | 9,437,394 |
| Videha Sadeha archival editions (archive.org) | collected | 15 | 1,008,392 |
| mppdainik.com (2023-11-29 → present, full history) | collected | 6,281 | 1,896,656 |
| maithilijindabaad.com (2024-09-01 → present) | collected | 591 | 1,014,851 |
| maithilijindabaad.com (pre-2024-09 archive, incl. pre-2022) | collected | 5,197 | 3,862,073 |
| esamaad.com (full history) | collected | 3,382 | 1,249,750 |
| mithimedia.in (Blogger-hosted, full history) | collected | 998 | 333,016 |
| simanchal.com (Janakpur, full history) | collected | 85 | 29,814 |
| navmithila.com (Wayback Machine, dead site) | collected | 65 | 22,237 |
| Maithili Wikipedia (`maiwiki` dump) | collected | 10,981 | 1,339,639 |
| **Total** | | **801,583** | **~48.4M words** |

Full per-source collection detail for the original 7 lives in
[`maithili/README.md`](maithili/README.md); the 7 added since aren't
written up there yet, but each has its own `scrape_*.py`/`import_*.py`
script under `maithili/scripts/` with the same provenance documented in
its docstring.

**Not in this table or the pipeline**: `archive.org` books' dictionary/
glossary works (same `maithili-books` item as the prose set above,
22 docs / 2,468,647 words) — `import_archive.py` already keeps these out
of the main prose collection (bad LM signal, "word: definition" entries),
and a later script (`scrape_archive_dictionaries_jsonl.py`) collected them
separately anyway "for completeness." They were never meant for training,
so they were dropped from both preprocessing scripts' source lists
entirely rather than run through the pipeline and discarded downstream.

## Preprocessing

Two independent stages per language (Hindi and Maithili never share code,
data, or output — see `hindi/scripts/preprocess_hindi.py` +
`postprocess_hindi.py` and their Maithili counterparts), run over every
source in the tables above:

**Stage 1 — clean, normalize, dedup** (`preprocess_*.py`): NFC-normalize,
strip HTML remnants/control chars, collapse whitespace, drop documents
that are too short or not majority-Devanagari, then drop exact duplicates
via a SHA-256 content hash — global across all of one language's sources,
with collected (scraped/curated) sources processed before imported (bulk
HF dataset) ones so a cross-source duplicate keeps the collected copy.
Output: `dataset/preprocessed_partial/` (Hindi) / `dataset/preprocessed/`
(Maithili).

**Stage 2 — PII, encoding, script, boilerplate** (`postprocess_*.py`),
run on stage 1's output, in order:

1. `ftfy`-based encoding repair (drops a document only if corruption is
   unrecoverable, e.g. >1% replacement characters after repair).
2. Regex redaction of emails/phone numbers found incidentally in page
   footers or contact sections (`[EMAIL]`/`[PHONE]` placeholders).
3. **Repeated-line stripping**: within each document, lines are compared
   after collapsing embedded digits (and surrounding whitespace) to a
   single placeholder, and any line whose normalized form repeats ≥3
   times is dropped. This is what catches a per-book running header/
   footer like archive_books' `मिथिलाक लोककला : अरिपन/ N` — the page
   number changes every time, so it can't be caught as an exact-repeated
   line, and hardcoding a pattern per book doesn't scale across the ~400
   individual archive.org items in this corpus.
4. Source-specific boilerplate stripping — PIB's release-footer/
   language-list block, Jagran/Bhaskar's "यह भी पढ़ें" related-link
   lines, Wikipedia's `श्रेणी:` category lines and empty trailing
   सन्दर्भ/बाह्य कड़ियाँ sections, archive.org OCR's page-number lines/
   "Scanned by CamScanner" stamp/repeated `videha.co.in` watermark, and
   mithimedia's `- - - - -` post-divider — each rule grounded in an
   actual pattern found by sampling stage 1's output, not guessed.
5. **Table-of-contents block stripping** (Maithili's archive.org sources
   only — Hindi has no book/journal source to apply this to): detects a
   contiguous *run* of short lines shaped like `<num>. <title> <num>`
   (tolerating OCR damage to either end, since requiring every individual
   line to match exactly missed real ToC entries) and drops the whole
   run once it's long/dense enough to be unambiguously a table of
   contents rather than a coincidental numbered list in prose.
6. A *segment*-level (not just whole-document) Devanagari-majority filter
   that drops individual off-script lines without discarding an
   otherwise-fine document — lowered to a 6-character floor (from an
   initial 15) after short English fragments like `and culture.`
   (12 chars) and `purposes.` (9 chars) were found slipping through
   verbatim in an archive_books sample.

Re-hashes and re-dedups afterward, since stripping can make two
previously-distinct documents identical. Output: `dataset/cleaned/`
(both languages). Remaining in-line character-level OCR garbling (stray
Latin/symbol fragments mixed into an otherwise-real line, e.g. from a
mis-OCR'd dot-leader or title-page graphic) is treated as an accepted
quality floor rather than chased further — reliably fixing it needs a
per-character OCR-confidence signal this pipeline doesn't have.

**Excluded entirely, not just filtered**: the Maithili archive.org
dictionary/glossary works (`archive_books_dictionaries`, 22 docs /
2,468,647 raw words) are dropped from both preprocessing scripts'
`SOURCES` lists outright, since they were never meant for training (see
the Maithili collection table above) — no point running "word:
definition" entries through a cleaning pipeline just to hold them for
later.

Both stages are **exact-dedup only** — no fuzzy/near-duplicate pass yet
(the Maithili side's own `check_source_overlap.py` MinHash methodology
was used to decide what to *scrape*, not applied generally at
preprocessing time), and script-majority is the only "language" signal
used, which can't separate Hindi from Sanskrit/Nepali/Bhojpuri or Hindi
from Maithili. Both are flagged as the two biggest remaining gaps.

**Final totals, post-preprocessing:**

| Language | Docs | Words | Emails redacted | Phones redacted |
|---|---:|---:|---:|---:|
| Hindi | 2,735,685 | **476,585,500** | 405 | 5,042 |
| Maithili | 605,075 | **38,780,956** | 2,073 | 1,525 |

Per-source breakdowns and drop reasons (low-quality, exact-dup,
unrecoverable encoding, too-short-after-stripping) are in
`dataset/preprocessed*/stats.json` and `dataset/cleaned/stats.json` for
each language.

## Not yet reflected in the totals above

- The layout-aware OCR pipeline (`ocr_pipeline/`) exists but hasn't been
  run against a scanned source that's counted in either table yet.
- Hindi has no equivalent yet of the Maithili side's overlap-check step —
  none of the Hindi web sources have been checked for redundancy against
  IndicCorpV2/GigaLekh before scraping.
- Fuzzy/near-duplicate dedup and real language identification (beyond
  script-majority) are the two biggest known preprocessing gaps — see
  [Preprocessing](#preprocessing) above.
