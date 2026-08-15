"""
Full scrape of maithilijindabaad.com from 2024-09-01 onward.

Site quirk: the standard /wp-json/ path is swallowed by a catch-all that
serves the homepage for every unknown route -- confirmed while sampling
this site (sample_news_sources.py); it's why /sitemap.xml and /feed/ are
unusable too. The REST API only works via the ?rest_route= query form.

Cutoff rationale: the site's pre-2022 archive overlaps IndicCorpV2 by
~47-51% (see check_source_overlap.py --label archive_pre2022, and
dataset/samples/overlap_report_archive_pre2022.json). Content from
2024-09 onward postdates that corpus entirely and is guaranteed novel,
without needing a per-article dedup pass against IndicCorpV2.

Run with the project venv (works from any cwd -- output is anchored to
../dataset/collected/maithilijindabaad/, not to this script's own
location):
    myenv/bin/python maithili/scripts/scrape_maithilijindabaad.py
"""

import os

from wp_scraper import scrape_source
from logging_setup import get_logger

log = get_logger("scrape_maithilijindabaad")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_ROOT = os.path.join(SCRIPT_DIR, "..", "dataset", "collected")

SOURCE_NAME = "maithilijindabaad"
API = "https://maithilijindabaad.com/?rest_route=/wp/v2/posts"
AFTER = "2024-09-01"


if __name__ == "__main__":
    scrape_source(name=SOURCE_NAME, api=API, after=AFTER, out_root=OUT_ROOT, log=log)
