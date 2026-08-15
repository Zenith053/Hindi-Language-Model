"""
Scrape maithilijindabaad.com's archive from BEFORE 2024-09-01 -- the
window deliberately excluded by scrape_maithilijindabaad.py.

Context: check_source_overlap.py found this site's pre-2022 archive
~47-51% overlapping with IndicCorpV2, which is why the earlier full
scrape (scrape_maithilijindabaad.py, still the canonical source for
2024-09-01 onward, written as one .txt file per article under
dataset/collected/maithilijindabaad/) was capped to start there. That
redundancy call has since been overridden: this fills in everything
before that cutoff, in the new JSONL format (source/url/text/words per
line) under dataset/collected/WebScrape/, so nothing from the site's history is
left uncollected. Downstream dedup against IndicCorpV2 is a separate
step, not done here.

This script and scrape_maithilijindabaad.py together cover the site's
entire history with no gap and no overlap (before/after the same
2024-09-01 boundary).

Run with the project venv (works from any cwd -- output is anchored to
../dataset/collected/WebScrape/, not to this script's own location):
    myenv/bin/python maithili/scripts/scrape_maithilijindabaad_archive_jsonl.py
"""

import os

from wp_scraper import scrape_source_jsonl
from logging_setup import get_logger

log = get_logger("scrape_maithilijindabaad_archive_jsonl")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_PATH = os.path.join(SCRIPT_DIR, "..", "dataset", "collected", "WebScrape",
                        "maithilijindabaad_pre2024-09.jsonl")

SOURCE_NAME = "maithilijindabaad"
API = "https://maithilijindabaad.com/?rest_route=/wp/v2/posts"
BEFORE = "2024-09-01"


if __name__ == "__main__":
    scrape_source_jsonl(source=SOURCE_NAME, api=API, out_path=OUT_PATH,
                        before=BEFORE, log=log)
