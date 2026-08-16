"""
Full scrape of mithimedia.in's entire post history (2012-07 -- present,
1,005 posts total).

Unlike mppdainik.com, mithimedia.in's history predates IndicCorpV2's crawl
window (~2021-2022), so pre-2022 posts here are not structurally guaranteed
novel the way mppdainik's are -- no overlap sample-check was run before this
scrape (explicit call to pull the full history regardless; see
check_source_overlap.py if a dedup pass against IndicCorpV2 is wanted later).

Site is Blogger-hosted, not WordPress (/wp-json/wp/v2/posts 404s; confirmed
via the `generator: blogger` meta tag and a working Blogger JSON feed at
/feeds/posts/default?alt=json), so this uses blogger_scraper.py rather than
wp_scraper.py.

Run with the project venv (works from any cwd -- output is anchored to
../dataset/collected/mithimedia/, not to this script's own location):
    myenv/bin/python maithili/scripts/scrape_mithimedia.py
"""

import os

from blogger_scraper import scrape_source
from logging_setup import get_logger

log = get_logger("scrape_mithimedia")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_ROOT = os.path.join(SCRIPT_DIR, "..", "dataset", "collected")

SOURCE_NAME = "mithimedia"
FEED = "https://www.mithimedia.in/feeds/posts/default"


if __name__ == "__main__":
    scrape_source(name=SOURCE_NAME, feed_url=FEED, out_root=OUT_ROOT, log=log)
