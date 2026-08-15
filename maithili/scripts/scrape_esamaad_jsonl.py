"""
Full scrape of esamaad.com -- its entire history, no date restriction.

Context: esamaad was previously left unscraped entirely. A sample check
(check_source_overlap.py) found esamaad's content ~75% overlapping with
IndicCorpV2 -- the site's been dormant since Jan 2021, squarely inside
that corpus's crawl window -- so a full scrape was judged not worth the
effort at the time. That redundancy call has since been overridden:
this collects the site in full regardless, in the new JSONL format
(source/url/text/words per line) under dataset/collected/WebScrape/.
Downstream
dedup against IndicCorpV2 is a separate step, not done here.

Run with the project venv (works from any cwd -- output is anchored to
../dataset/collected/WebScrape/, not to this script's own location):
    myenv/bin/python maithili/scripts/scrape_esamaad_jsonl.py
"""

import os

from wp_scraper import scrape_source_jsonl
from logging_setup import get_logger

log = get_logger("scrape_esamaad_jsonl")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_PATH = os.path.join(SCRIPT_DIR, "..", "dataset", "collected", "WebScrape",
                        "esamaad.jsonl")

SOURCE_NAME = "esamaad"
API = "https://esamaad.com/wp-json/wp/v2/posts"


if __name__ == "__main__":
    scrape_source_jsonl(source=SOURCE_NAME, api=API, out_path=OUT_PATH, log=log)
