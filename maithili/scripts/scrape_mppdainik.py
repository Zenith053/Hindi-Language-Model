"""
Full scrape of mppdainik.com from 2023-11-29 onward (the site's very
first post -- this is its entire history).

Cutoff note: the whole site postdates IndicCorpV2's crawl (~2021-2022),
so its content is structurally guaranteed zero-overlap regardless of
date (see check_source_overlap.py; mppdainik had 0 posts in the
archive_pre2022 window because the site didn't exist yet). An earlier
run used 2024-09-01 only to align with maithilijindabaad's cutoff, which
left ~9 months (2023-11-29 to 2024-08-31) of equally novel content
uncollected -- this now pulls all of it. Re-running is resume-safe: posts
already saved (by id) are skipped.

Run with the project venv (works from any cwd -- output is anchored to
../dataset/collected/mppdainik/, not to this script's own location):
    myenv/bin/python maithili/scripts/scrape_mppdainik.py
"""

import os

from wp_scraper import scrape_source
from logging_setup import get_logger

log = get_logger("scrape_mppdainik")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_ROOT = os.path.join(SCRIPT_DIR, "..", "dataset", "collected")

SOURCE_NAME = "mppdainik"
API = "https://mppdainik.com/wp-json/wp/v2/posts"
AFTER = "2023-11-29"


if __name__ == "__main__":
    scrape_source(name=SOURCE_NAME, api=API, after=AFTER, out_root=OUT_ROOT, log=log)
