"""
Full scrape of simanchal.com (Janakpur-based Maithili news portal) -- its
entire history, one JSONL record per article under dataset/collected/
WebScrape/, same {source, url, text, words} layout as the other WebScrape
sources (see scrape_esamaad_jsonl.py, scrape_videha_issues_jsonl.py).

Site is a custom PHP news-portal template, not WordPress or Blogger --
/wp-json/ 404s, no generator meta, no Blogger feed, and sitemap.xml/
robots.txt list no machine-readable article index. Confirmed by inspecting
the homepage: articles live at post.php?post_id=N (the og:url meta tag on
every page gives away the pattern) and category listings at
category.php?category_id=N. No REST API or RSS feed exists, so this walks
post_id sequentially rather than paginating a list endpoint.

post_id range: manually probed 1..300 -- id=1 and id>=88 redirect (302 to
index.php, i.e. "not found"); 2..87 are all valid with no gaps (86 posts
total -- a small site). Rather than hardcode that upper bound, this walks
post_id from 1 upward and stops once it hits MISS_STREAK_LIMIT consecutive
invalid ids, so a re-run after the site adds more posts picks them up too.

Note on robots.txt: unlike mppdainik.com/mithimedia.in (plain robots.txt,
no AI-specific directives), simanchal.com's robots.txt carries Cloudflare's
Content Signals Policy, which leaves the ai-train signal unset -- per the
policy's own wording that means "neither granted nor restricted", not an
explicit denial. Flagged to and confirmed with the user before scraping.

Run with the project venv (works from any cwd -- output is anchored to
../dataset/collected/WebScrape/, not to this script's own location):
    myenv/bin/python maithili/scripts/scrape_simanchal_jsonl.py
"""

import json
import os
import re
import time

import requests
from bs4 import BeautifulSoup

from logging_setup import get_logger

log = get_logger("scrape_simanchal_jsonl")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_PATH = os.path.join(SCRIPT_DIR, "..", "dataset", "collected", "WebScrape",
                        "simanchal.jsonl")

SOURCE_NAME = "simanchal"
BASE = "https://www.simanchal.com/post.php"
REQUEST_DELAY = 1.0  # seconds between requests -- be polite
TIMEOUT = 30
MAX_RETRIES = 5
RETRY_DELAY = 5  # seconds; doubles each attempt
MISS_STREAK_LIMIT = 10  # consecutive invalid post_ids before assuming end-of-range
MIN_WORDS = 20


def _get_with_retry(post_id: int):
    url = f"{BASE}?post_id={post_id}"
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            return requests.get(url, timeout=TIMEOUT, allow_redirects=False)
        except requests.exceptions.RequestException as e:
            if attempt == MAX_RETRIES:
                raise
            delay = RETRY_DELAY * (2 ** (attempt - 1))
            log.warning(f"  post_id={post_id} request failed ({e}), retrying in {delay}s "
                       f"({attempt}/{MAX_RETRIES})...")
            time.sleep(delay)


def fetch_article(post_id: int) -> str | None:
    """Returns extracted article text, or None if post_id doesn't resolve
    to a real post (invalid ids 302-redirect to the homepage instead of
    404ing). .post-text (nested inside .post-content) holds just the
    article body paragraphs -- .post-content alone also picks up the
    author/timestamp/view-count info-box, which isn't article text."""
    resp = _get_with_retry(post_id)
    if resp.status_code != 200:
        return None
    # Page declares UTF-8 (<meta charset="UTF-8">) and mostly is, but a
    # handful of bytes elsewhere on the page (outside the article body --
    # verified by spot-check) aren't valid UTF-8, so a strict decode
    # raises. requests' own encoding guess (apparent_encoding, via
    # chardet) is worse: it misdetected this UTF-8 Devanagari content as
    # MacCyrillic, producing silently-wrong mojibake instead of an error.
    # Decoding as UTF-8 with errors="replace" trusts the page's declared
    # encoding and only substitutes the few genuinely-bad bytes, which
    # spot-checks confirmed all fall outside .post-text.
    html = resp.content.decode("utf-8", errors="replace")
    soup = BeautifulSoup(html, "html.parser")
    body = soup.select_one(".post-content .post-text")
    if body is None:
        return None
    for tag in body(["script", "style"]):
        tag.decompose()
    text = body.get_text(separator=" ")
    return re.sub(r"\s+", " ", text).strip()


def main():
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)

    seen_urls = set()
    saved = 0
    total_words = 0
    if os.path.exists(OUT_PATH):
        with open(OUT_PATH, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                seen_urls.add(rec["url"])
                saved += 1
                total_words += rec["words"]
        log.info(f"resuming: {saved} records already in {OUT_PATH}")

    skipped_short = 0
    errors = 0
    miss_streak = 0
    post_id = 1

    log.info(f"[{SOURCE_NAME}] scraping post_id=1.. from {BASE} ...")

    with open(OUT_PATH, "a", encoding="utf-8") as out_f:
        while miss_streak < MISS_STREAK_LIMIT:
            url = f"{BASE}?post_id={post_id}"
            if url in seen_urls:
                miss_streak = 0
                post_id += 1
                continue

            try:
                text = fetch_article(post_id)
            except Exception as e:
                errors += 1
                log.error(f"[{SOURCE_NAME}] post_id={post_id} failed: {e}")
                text = None

            if text is None:
                miss_streak += 1
            else:
                miss_streak = 0
                words = len(text.split())
                if words >= MIN_WORDS:
                    rec = {"source": SOURCE_NAME, "url": url, "text": text, "words": words}
                    out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    out_f.flush()
                    saved += 1
                    total_words += words
                    log.info(f"[{SOURCE_NAME}] post_id={post_id} OK ({words} words)")
                else:
                    skipped_short += 1
                    log.info(f"[{SOURCE_NAME}] post_id={post_id} too short, skipped")

            post_id += 1
            time.sleep(REQUEST_DELAY)

    log.info(f"[{SOURCE_NAME}] DONE: {saved} records, {total_words:,} words "
             f"({skipped_short} too short, {errors} errors)")
    log.info(f"[{SOURCE_NAME}] saved to: {OUT_PATH}")


if __name__ == "__main__":
    main()
