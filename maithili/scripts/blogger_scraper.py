"""
Shared Blogger JSON feed full-scrape core -- the Blogger equivalent of
wp_scraper.py, used for mithimedia.in (mithimedia.in is Blogger-hosted,
not WordPress -- /wp-json/wp/v2/posts 404s there; confirmed via the
`generator: blogger` meta tag on the homepage and a working response at
/feeds/posts/default?alt=json).

Key difference from the WP scraper: Blogger's feed API ignores whatever
max-results you ask for above 150 and silently caps each page at 150
entries (confirmed empirically -- max-results=500 still returned exactly
150), so pagination walks start-index in fixed steps of 150 rather than
following an X-WP-TotalPages header. The feed already includes full
content.$t per entry, same one-request-per-~150-posts efficiency as the
WP list endpoint.
"""

import csv
import json
import os
import re
import time

import requests
from bs4 import BeautifulSoup

REQUEST_DELAY = 1.0  # seconds between paginated requests -- be polite
TIMEOUT = 30
PER_PAGE = 150  # Blogger's actual per-request cap, regardless of max-results
MAX_RETRIES = 5
RETRY_DELAY = 5  # seconds; doubles each attempt

POST_ID_RE = re.compile(r"\.post-(\d+)$")
URL_SLUG_RE = re.compile(r"/([^/]+)\.html$")


def _get_with_retry(feed_url, params, log):
    """A transient failure shouldn't crash a multi-page scrape and lose
    everything fetched so far."""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            return requests.get(feed_url, params=params, timeout=TIMEOUT)
        except requests.exceptions.RequestException as e:
            if attempt == MAX_RETRIES:
                raise
            delay = RETRY_DELAY * (2 ** (attempt - 1))
            log.warning(f"  request failed ({e}), retrying in {delay}s "
                       f"({attempt}/{MAX_RETRIES})...")
            time.sleep(delay)


def html_to_text(html: str) -> str:
    soup = BeautifulSoup(html or "", "html.parser")
    for tag in soup(["script", "style"]):
        tag.decompose()
    text = soup.get_text(separator=" ")
    return re.sub(r"\s+", " ", text).strip()


def post_id(entry: dict) -> str:
    m = POST_ID_RE.search(entry.get("id", {}).get("$t", ""))
    return m.group(1) if m else "unknown"


def post_url(entry: dict) -> str:
    for link in entry.get("link", []):
        if link.get("rel") == "alternate":
            return link.get("href", "")
    return ""


def post_filename(entry: dict) -> str:
    date = (entry.get("published", {}).get("$t") or "")[:10]
    m = URL_SLUG_RE.search(post_url(entry))
    slug = re.sub(r"[^\w\-]", "_", m.group(1)) if m else "untitled"
    return f"{date}_{post_id(entry)}_{slug}.txt"


def iter_posts(feed_url: str, *, log):
    """Yield every post entry (dict, full Atom/JSON fields including
    content.$t), paginating the Blogger feed via start-index. Blogger's
    feed is 1-indexed and stops returning entries once start-index passes
    the total post count."""
    start_index = 1
    while True:
        params = {
            "alt": "json",
            "max-results": PER_PAGE,
            "start-index": start_index,
        }
        resp = _get_with_retry(feed_url, params, log)
        resp.raise_for_status()
        entries = resp.json().get("feed", {}).get("entry", [])
        if not entries:
            break

        yield from entries

        log.info(f"  start-index {start_index} ({len(entries)} posts)")
        if len(entries) < PER_PAGE:
            break
        start_index += len(entries)
        time.sleep(REQUEST_DELAY)


def scrape_source(name: str, feed_url: str, out_root: str, log,
                   min_words: int = 20) -> dict:
    out_dir = os.path.join(out_root, name)
    os.makedirs(out_dir, exist_ok=True)
    manifest_path = os.path.join(out_dir, "manifest.csv")
    stats_path = os.path.join(out_dir, "stats.json")

    total_words = 0
    saved = 0
    skipped_existing = 0
    skipped_short = 0
    errors = 0

    log.info(f"[{name}] scraping full history from {feed_url} ...")

    with open(manifest_path, "w", newline="", encoding="utf-8") as man_f:
        writer = csv.writer(man_f)
        writer.writerow(["id", "date", "url", "filename", "words", "status"])

        for entry in iter_posts(feed_url, log=log):
            pid = post_id(entry)
            date = (entry.get("published", {}).get("$t") or "")[:10]
            url = post_url(entry)
            fname = post_filename(entry)
            out_path = os.path.join(out_dir, fname)

            if os.path.exists(out_path):
                words = len(open(out_path, encoding="utf-8").read().split())
                total_words += words
                saved += 1
                skipped_existing += 1
                writer.writerow([pid, date, url, fname, words, "ok"])
                continue

            try:
                text = html_to_text(entry.get("content", {}).get("$t", ""))
                if text and len(text.split()) >= min_words:
                    with open(out_path, "w", encoding="utf-8") as f:
                        f.write(text + "\n")
                    words = len(text.split())
                    total_words += words
                    saved += 1
                    writer.writerow([pid, date, url, fname, words, "ok"])
                else:
                    skipped_short += 1
                    writer.writerow([pid, date, url, "", 0, "empty_or_short"])
            except Exception as e:
                errors += 1
                writer.writerow([pid, date, url, "", 0, f"error: {e}"])
                log.error(f"[{name}] post {pid} failed: {e}")

    stats = {
        "source": name,
        "feed": feed_url,
        "saved_articles": saved,
        "skipped_existing": skipped_existing,
        "skipped_short": skipped_short,
        "errors": errors,
        "total_words": total_words,
    }
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    log.info(f"[{name}] DONE: {saved} articles, {total_words:,} words "
             f"({skipped_existing} already had, {skipped_short} too short, "
             f"{errors} errors)")
    log.info(f"[{name}] saved under: {out_dir}")
    return stats
