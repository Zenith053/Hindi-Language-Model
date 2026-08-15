# Maithili corpus collection

Monolingual Maithili (`mai`) text collection for from-scratch language model
pretraining. This document is the log of *how* the corpus was assembled and
verified — one section per source, in the order they were collected — plus
the overlap check that decided which news sites were worth a full scrape.

## Current totals

| Source | Type | Docs/files | Words |
|---|---|---:|---:|
| IndicCorpV2 (`ai4bharat/IndicCorpV2`, split `mai_Deva`) | imported | 455,775 | 13,781,673 |
| Sangraha (`ai4bharat/sangraha`, config `verified`, split `mai`) | imported | 20,153 | 9,155,372 |
| IITB IndicMonoDoc (`cfilt/IITB-IndicMonoDoc`) | imported | 84,622 | 1,476,080 |
| archive.org books (`archive.org/details/maithili-books`) | collected | 103 | 3,759,802 |
| mppdainik.com (2023-11-29 → present, full history) | collected | 6,281 | 1,896,656 |
| maithilijindabaad.com (2024-09-01 → present) | collected | 591 | 1,014,851 |
| navmithila.com (Wayback Machine, dead site) | collected | 65 | 22,237 |
| **Total** | | | **~31.1M words** |

`dataset/imported/` holds bulk corpora pulled whole from an existing dataset
(one file per source, doc-per-line). `dataset/collected/` holds curated or
scraped sources where each document is kept as its own file, since these were
assembled one item/article at a time rather than downloaded as a single blob.

## 1. IndicCorpV2 — `scripts/import_indiccorp_maithili.py`

Streams the `mai_Deva` split of `ai4bharat/IndicCorpV2` in full (no
byte/word cap — the whole split is only ~13.8M words). Streamed rather than
loaded whole into memory. This is the corpus every later source is checked
against for overlap (see §7), since it's the largest and most likely to
already contain any given Maithili news site's content.

- Output: `dataset/imported/indiccorp/indiccorp_maithili.txt` + `stats.json`
- Result: 455,775 docs, 13,781,673 words

## 2. Sangraha — `scripts/import_sangraha_maithili.py`

`ai4bharat/sangraha`, `verified` config, `mai` split — taken whole (single
~45MB parquet, no unverified/synthetic Maithili data exists in this dataset).
Streamed.

- Output: `dataset/imported/sangraha/sangraha_maithili.txt` + `stats.json`
- Result: 20,153 docs, 9,155,372 words

## 3. IITB IndicMonoDoc — `scripts/import_iitb_maithili.py`

`cfilt/IITB-IndicMonoDoc` has no usable `datasets`-library split for
per-language access — the real data is plain `.txt` shards
(`mai/shard-0.txt` .. `shard-4.txt`) under a per-language directory, each
document wrapped in `<DOC_START>`/`<DOC_END>` markers. Streamed directly over
HTTP rather than via `load_dataset`, stripping the markers.

- Output: `dataset/imported/iitb/iitb_maithili.txt` + `stats.json`
- Result: 84,622 lines, 1,476,080 words (target was 180M words — IITB's
  Maithili shards simply don't contain that much; all 5 shards were used)

## 4. archive.org books — `scripts/import_archive.py`

Downloads every pre-OCR'd `_djvu.txt` from `archive.org/details/maithili-books`,
**excluding dictionary/glossary/word-list works** (keyword match on
`dictionary`, `kosh`, `shabdavali`/`sabdavali`, `shabda_kalpadrum`,
`shabda_sanchayan` — "kosh"-family classical lexicon titles genuinely are
dictionaries in this literary tradition, confirmed rather than assumed).
Dictionaries are "word: definition" structured entries — bad signal for
language modeling even though some are large files.

Each book saved as its own file (matches the source: 125 independently
scanned books bundled under one archive.org item, not a single corpus). Skips
already-downloaded files on re-run (resumable), with retries (timeout 60s,
5 attempts) on both the metadata fetch and each file download after an
earlier run hit unhandled timeouts.

- Output: `dataset/collected/archive_books/*.txt` + per-run log
- Result: 103 prose books (22 dictionary/glossary works excluded), 3,759,802 words

## 5. navmithila.com — `scripts/navmithila_archive.py`

Dead Blogger-hosted news blog, pulled from the Wayback Machine via the CDX
Server API (`matchType=domain`, `filter=statuscode:200`) rather than
crawling link-by-link. Only 151 URLs are archived at all for this domain.

Two things this had to get right that a naive CDX scan misses:
- **Listing follow-through.** The CDX domain scan only finds URLs Wayback
  crawled *directly*. 7 listing pages (homepage, label archives, date
  pagination) were separately crawled and their post links diffed against
  the CDX set — this surfaced 23 additional articles never independently
  captured, some with no Wayback snapshot at all (logged as `no_snapshot`,
  not silently dropped).
- **Content selector.** `post-body`/`entry-content` (Blogger's standard
  classes) were verified against real fetched pages across 2015–2019
  captures before use, rather than assumed from documentation — an early
  grep-based check had falsely suggested these classes were absent because
  it matched CSS-only occurrences inside a `<style>` block.

- Output: `dataset/collected/navmithila/*.txt` + `manifest.csv` (every URL
  attempted, with status: `ok` / `empty_or_short` / `no_snapshot` /
  `lookup_failed` / `error`)
- Result: 65 articles, 22,237 words (of 106 discovered article URLs total —
  the rest had no surviving Wayback snapshot or hit transient fetch errors)

## 6. Sampling esamaad.com, maithilijindabaad.com, mppdainik.com

Before committing to a full scrape of any candidate news source, each was
sample-checked (`scripts/sample_news_sources.py`, ~25 posts via WordPress
REST API) for content overlap against IndicCorpV2 — see §7. All three turned
out to be WordPress, but not at the same API path:

- **esamaad.com**, **mppdainik.com** — standard `/wp-json/wp/v2/posts`.
- **maithilijindabaad.com** — the standard path is swallowed by a catch-all
  that serves the homepage for every unknown route (so `/sitemap.xml` and
  `/feed/` are unusable too). The REST API only works via the documented
  `?rest_route=/wp/v2/posts` fallback for sites without pretty-permalink
  REST routing.

## 7. MinHash overlap check against IndicCorpV2

**Method.** `scripts/check_source_overlap.py`. IndicCorpV2 stores documents
as short fragments (median 9 words/line, 75% under 30 words), while the news
samples are full articles (median 380–884 words). Comparing whole documents
would report near-0% overlap as a pure granularity artifact — Jaccard between
a 400-word article and a 9-word corpus line tops out around 0.01 regardless
of actual content reuse. So comparison was done at matched granularity:
both sides split into danda-delimited segments (≥12 words to carry enough
shingles to judge), with two independent measures computed per site:

1. **MinHash + LSH near-duplicate segments** — 5-word shingles, 128
   permutations, Jaccard threshold 0.6. At sentence granularity a 20-word
   segment has ~16 shingles, so 0.6 means ~10 shared — the same sentence
   with light edits. (Exact-match hashing run first as a cheaper pass for
   verbatim reuse.)
2. **5-gram containment** — exact fraction of the sample's 5-word shingles
   found anywhere in the corpus. Immune to the segmentation choice above, so
   it serves as a check on measure 1.

Every positive match was spot-verified by hand — real corpus lines containing
the matched text were pulled and read, not just counted.

**Critical fix mid-check: the date-window confound.** An initial pass using
each site's *most recent* posts showed esamaad at ~75% overlap but the other
two sites at ~0%. That 0% was an artifact, not a finding: mppdainik's recent
posts were from 2026 and maithilijindabaad's from mid-2026, both years after
IndicCorpV2 was crawled (~2021–2022) — zero overlap was guaranteed by date
alone, regardless of how redundant the sites actually are. `--before` was
added to the sampler and each site's **pre-2022 archive** was pulled instead
(the only window that can fairly test overlap against this corpus).

**Results** (`dataset/samples/overlap_report_recent.json` and
`overlap_report_archive_pre2022.json`):

| Site | Window tested | Segment near-dup | 5-gram containment | Verdict |
|---|---|---:|---:|---|
| **esamaad.com** | 2020-09 – 2021-01 (site's own most recent — it's been dormant since; already the fair window) | **74.6%** | **76.3%** | Skip full scrape. Site is dormant, and its entire recent history sits squarely inside IndicCorpV2's crawl window — largely redundant. |
| **maithilijindabaad.com** | 2021-12 (explicit `--before 2022-01-01`) | **46.8%** | **51.3%** | Archive substantially overlaps — this is *why* the full scrape (§8) is restricted to 2024-09-01 onward instead of pulling the site's full history. |
| **mppdainik.com** | *no pre-2022 posts exist* | 0% | 0% | Not a low-overlap measurement — a structural fact. The site's first-ever post is 2023-11-29, almost two years after IndicCorpV2 was crawled, so zero overlap is guaranteed regardless of sampling window. |

## 8. Full scrapes — `scripts/wp_scraper.py`, `scrape_mppdainik.py`, `scrape_maithilijindabaad.py`

Directly informed by §7. Both sites' `/wp/v2/posts` **list** endpoint already
returns full `content.rendered` per post, so a full scrape is paginated list
requests (~1 request per 100 posts) rather than one request per article —
what looked like a 3–4 hour job by page-count was ~5 minutes in practice.

- **mppdainik.com**: scraped from **2023-11-29** — its actual first post, i.e.
  its *entire history*. Safe in full because the whole site postdates
  IndicCorpV2 (§7). An initial run used 2024-09-01 to align with
  maithilijindabaad's cutoff, then was re-run with the earlier date once that
  gap was noticed — the ~9 additional months added 2,530 articles / 781,085
  words. Resume-safe by post id, so the re-run didn't refetch anything.
- **maithilijindabaad.com**: scraped from **2024-09-01** onward only —
  *not* full history, specifically because §7 found the pre-2022 archive
  ~47–51% redundant with IndicCorpV2. 2024-09 onward postdates that corpus
  entirely and is guaranteed novel without a per-article dedup pass.

Each article saved as its own file (`YYYY-MM-DD_<postid>_<slug>.txt`,
matching the archive_books/navmithila convention), with a per-source
`manifest.csv` (id, date, url, filename, words, status) and `stats.json`.
A transient DNS failure crashed the first maithilijindabaad run after page 1
(no retry existed around the paginated list request) — `wp_scraper.py` now
retries with exponential backoff (5 attempts, 5s→80s) before giving up, and
the resume-by-existing-file logic meant re-running lost no progress.

- Output: `dataset/collected/mppdainik/`, `dataset/collected/maithilijindabaad/`
- Result: 6,281 + 591 = 6,872 articles, 2,911,507 words — both windows
  guaranteed novel relative to IndicCorpV2 by the overlap check above, not
  by assumption.

## Shared infrastructure

- **`scripts/logging_setup.py`** — `get_logger("script_name")` writes to a
  single persistent `logs/maithili.log` (append mode) and mirrors to the
  terminal. Adopted by the archive.org and navmithila/WordPress scripts;
  older import scripts still use plain `print()`.
- **Path convention** — every script anchors output to
  `os.path.dirname(os.path.abspath(__file__))`-relative paths, so
  `myenv/bin/python maithili/scripts/<script>.py` works from any cwd. Two
  scripts (`import_archive.py`, `navmithila_archive.py`) originally used bare
  relative paths that silently wrote wherever the script happened to be run
  from — fixed during collection.
- **Resume safety** — every collection script skips files/posts already
  present on disk (by filename or post id) before fetching, so an
  interrupted run can always be safely re-launched.

## Not yet collected

`dataset/resources/resources.txt` also lists **esamaad.com** as a candidate
— explicitly *not* scraped, per §7: it's dormant since Jan 2021 and ~75%
redundant with IndicCorpV2. Full-scrape effort would be better spent
elsewhere (e.g. more archive.org collections, which returned 3.76M words
from 103 items — the highest yield-per-effort source so far) than on a
source already known to be largely duplicate content.
