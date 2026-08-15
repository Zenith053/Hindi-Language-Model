"""
Pull all archived Maithili news articles from navmithila.com via the
Wayback Machine, using the CDX Server API to enumerate every captured URL
(instead of crawling link-by-link, which is slow and fragile).

Site is Blogger-hosted (URL pattern: /YYYY/MM/slug.html for posts,
/p/slug.html for static pages like About/Contact -- we filter to keep
only the post pattern).

Install first:
    pip install requests beautifulsoup4 --break-system-packages

Run with the project venv (works from any cwd -- output is anchored to
../dataset/collected/navmithila/, not to this script's own location).
Each article is saved as its own file (not merged), matching how the
archive.org books source is stored, since this is a collected/curated
source rather than a bulk imported corpus:
    myenv/bin/python maithili/scripts/navmithila_archive.py
"""

import csv
import os
import re
import time
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

from logging_setup import get_logger

log = get_logger("navmithila_archive")

DOMAIN = "navmithila.com"
CDX_API = "https://web.archive.org/cdx/search/cdx"

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(SCRIPT_DIR, "..", "dataset", "collected", "navmithila")
os.makedirs(OUT_DIR, exist_ok=True)
MANIFEST_PATH = os.path.join(OUT_DIR, "manifest.csv")

# Post URL -> unique output filename, e.g.
# https://www.navmithila.com/2016/07/blog-post_18.html -> 2016_07_blog-post_18.txt
# (slug alone isn't unique -- "blog-post.html" repeats across many months).
ARTICLE_PATH_RE = re.compile(r"/(\d{4})/(\d{2})/([^/]+)\.html$")


def article_filename(url: str) -> str:
    m = ARTICLE_PATH_RE.search(url)
    year, month, slug = m.group(1), m.group(2), m.group(3)
    safe_slug = re.sub(r"[^\w\-]", "_", slug)
    return f"{year}_{month}_{safe_slug}.txt"

# Blogger post URLs look like /YYYY/MM/slug.html -- static pages (About,
# Contact, label/search pages) look like /p/slug.html or /search/... --
# we only want real articles.
POST_URL_RE = re.compile(r"/\d{4}/\d{2}/[^/]+\.html$")

# Listing pages that link out to posts but aren't posts themselves: the
# homepage, Blogger label/category archives, and date-paginated search
# results ("older posts"). The CDX dump only guarantees it captured a URL
# if something crawled *that exact URL* -- a post linked only from one of
# these listings, and never independently crawled, won't show up in the
# CDX article scan at all. So we also crawl these listings and pull out
# any post links CDX missed.
LISTING_URL_RES = [
    re.compile(r"^https?://(www\.)?navmithila\.com(:\d+)?/?$"),
    re.compile(r"^https?://(www\.)?navmithila\.com(:\d+)?/search/label/"),
    re.compile(r"^https?://(www\.)?navmithila\.com(:\d+)?/search\?updated-max="),
]

REQUEST_DELAY = 1.0  # seconds between requests -- be polite to Wayback


def is_listing_url(url: str) -> bool:
    return any(p.match(url) for p in LISTING_URL_RES)


class WaybackClient:
    """Centralizes every CDX/Wayback HTTP request this script makes,
    behind one timeout + retry policy. A single transient failure on any
    one lookup is retried in place rather than taking down the whole run;
    callers only see an exception once retries are exhausted, and decide
    from there whether to skip-and-log or propagate."""

    def __init__(self, timeout: float = 30, retries: int = 2, retry_delay: float = 3):
        self.timeout = timeout
        self.retries = retries
        self.retry_delay = retry_delay

    def _get(self, url, params=None, timeout=None):
        attempt = 0
        while True:
            attempt += 1
            try:
                resp = requests.get(url, params=params, timeout=timeout or self.timeout)
                resp.raise_for_status()
                return resp
            except Exception as e:
                if attempt > self.retries:
                    raise
                log.warning(f"  request failed ({e}), retrying ({attempt}/{self.retries})...")
                time.sleep(self.retry_delay)

    def cdx_scan(self, domain: str):
        """Every captured URL under a domain, one snapshot per unique URL
        (collapse=urlkey dedupes to the latest, matchType=domain catches
        www./non-www/port variants too)."""
        params = {
            "url": domain,
            "matchType": "domain",
            "output": "json",
            "fl": "timestamp,original",
            "collapse": "urlkey",
            "filter": "statuscode:200",
            "limit": "100000",
        }
        rows = self._get(CDX_API, params=params, timeout=60).json()
        return rows[1:] if rows else []

    def find_latest_snapshot(self, url: str):
        """Per-URL CDX lookup -- confirms whether Wayback holds a snapshot
        of this exact URL at all, for links discovered via a listing page
        rather than the domain-wide scan."""
        params = {
            "url": url,
            "output": "json",
            "fl": "timestamp",
            "filter": "statuscode:200",
            "collapse": "urlkey",
            "limit": "1",
        }
        rows = self._get(CDX_API, params=params).json()
        return rows[1][0] if len(rows) >= 2 else None

    def fetch_snapshot_html(self, timestamp: str, url: str) -> str:
        """Raw archived HTML via the 'id_' trick (no Wayback toolbar/banner
        injected)."""
        wayback_url = f"https://web.archive.org/web/{timestamp}id_/{url}"
        return self._get(wayback_url).text


wayback = WaybackClient()


def list_archived_urls():
    """Scan the CDX API for every captured URL under this domain.
    Returns (articles, listing_pages) -- the latter feeds the
    follow-through discovery step below."""
    log.info("Querying Wayback CDX API for all captured URLs...")
    data_rows = wayback.cdx_scan(DOMAIN)
    log.info(f"Total captured URLs (all types): {len(data_rows)}")

    articles = []
    listing_pages = []
    for timestamp, original in data_rows:
        if POST_URL_RE.search(original):
            articles.append((timestamp, original))
        elif is_listing_url(original):
            listing_pages.append((timestamp, original))

    log.info(f"Filtered to article-pattern URLs: {len(articles)}")
    log.info(f"Listing pages to crawl for follow-through discovery: {len(listing_pages)}")
    return articles, listing_pages


def discover_via_listings(listing_pages, known_urls):
    """Fetch each listing page (homepage/label/search-pagination) and pull
    out post links CDX's domain-wide scan didn't independently capture.
    For each newly-found link, look up its own snapshot via CDX -- a post
    that was only ever linked from a listing, and never itself crawled,
    genuinely has no snapshot to fetch, and we report that rather than
    trying (and failing) to fetch it."""
    discovered_paths = set()
    log.info(f"Crawling {len(listing_pages)} listing pages for additional post links...")
    for i, (timestamp, url) in enumerate(listing_pages, 1):
        try:
            html = wayback.fetch_snapshot_html(timestamp, url)
            soup = BeautifulSoup(html, "html.parser")
            for a in soup.find_all("a", href=True):
                abs_url = urljoin(url, a["href"])
                if "navmithila.com" in urlparse(abs_url).netloc and POST_URL_RE.search(abs_url):
                    discovered_paths.add(abs_url)
            log.info(f"  [{i}/{len(listing_pages)}] scanned: {url}")
        except Exception as e:
            log.warning(f"  [{i}/{len(listing_pages)}] listing fetch failed: {url} -- {e}")
        time.sleep(REQUEST_DELAY)

    new_urls = sorted(discovered_paths - known_urls)
    log.info(f"New post links found via listings (not in CDX article scan): {len(new_urls)}")

    extra_articles = []
    no_snapshot = []
    lookup_failed = []
    for i, url in enumerate(new_urls, 1):
        try:
            ts = wayback.find_latest_snapshot(url)
        except Exception as e:
            # Retries inside WaybackClient are already exhausted by this
            # point -- a transient failure here isn't the same as a
            # confirmed "never archived", so keep it in its own bucket
            # rather than conflating it with no_snapshot.
            lookup_failed.append(url)
            log.warning(f"  [{i}/{len(new_urls)}] snapshot lookup failed: {url} -- {e}")
            time.sleep(REQUEST_DELAY)
            continue

        if ts:
            extra_articles.append((ts, url))
            log.info(f"  [{i}/{len(new_urls)}] snapshot found: {url}")
        else:
            no_snapshot.append(url)
            log.info(f"  [{i}/{len(new_urls)}] NO SNAPSHOT (linked but never archived): {url}")
        time.sleep(REQUEST_DELAY)

    return extra_articles, no_snapshot, lookup_failed


def fetch_article_text(timestamp: str, original_url: str) -> str:
    """Fetch the archived snapshot and extract the article body.
    'id_' suffix on the timestamp returns the raw original page without
    Wayback's toolbar/banner injected."""
    html = wayback.fetch_snapshot_html(timestamp, original_url)
    soup = BeautifulSoup(html, "html.parser")

    # Blogger's standard post-content container class. If this site uses
    # a custom template, inspect one saved page manually and adjust the
    # selector below.
    body = soup.find(class_="post-body") or soup.find(class_="entry-content")
    if body is None:
        return ""

    # Strip embedded scripts/styles that sometimes land inside post-body
    for tag in body.find_all(["script", "style"]):
        tag.decompose()

    text = body.get_text(separator="\n", strip=True)
    return text


def main():
    articles, listing_pages = list_archived_urls()

    known_urls = {url for _, url in articles}
    extra_articles, no_snapshot, lookup_failed = discover_via_listings(listing_pages, known_urls)
    articles.extend(extra_articles)
    log.info(f"Total articles to fetch (CDX scan + listing follow-through): {len(articles)}")

    total_words = 0
    saved_count = 0
    with open(MANIFEST_PATH, "w", newline="", encoding="utf-8") as man_f:

        writer = csv.writer(man_f)
        writer.writerow(["timestamp", "url", "filename", "words", "status"])

        for url in no_snapshot:
            writer.writerow(["", url, "", 0, "no_snapshot"])
        for url in lookup_failed:
            writer.writerow(["", url, "", 0, "lookup_failed"])

        for i, (timestamp, url) in enumerate(articles, 1):
            fname = article_filename(url)
            out_path = os.path.join(OUT_DIR, fname)

            if os.path.exists(out_path):
                words = len(open(out_path, encoding="utf-8").read().split())
                total_words += words
                saved_count += 1
                writer.writerow([timestamp, url, fname, words, "ok"])
                log.info(f"[{i}/{len(articles)}] Skipping (already downloaded): {url}")
                continue

            try:
                text = fetch_article_text(timestamp, url)
                if text and len(text.split()) >= 20:  # skip near-empty pages
                    with open(out_path, "w", encoding="utf-8") as out_f:
                        out_f.write(text.strip() + "\n")
                    words = len(text.split())
                    total_words += words
                    saved_count += 1
                    writer.writerow([timestamp, url, fname, words, "ok"])
                    log.info(f"[{i}/{len(articles)}] OK ({words} words): {url}")
                else:
                    writer.writerow([timestamp, url, "", 0, "empty_or_short"])
                    log.info(f"[{i}/{len(articles)}] SKIP (too short): {url}")
            except Exception as e:
                writer.writerow([timestamp, url, "", 0, f"error: {e}"])
                log.error(f"[{i}/{len(articles)}] ERROR: {url} -- {e}")

            time.sleep(REQUEST_DELAY)

    log.info("--- DONE ---")
    log.info(f"Articles saved: {saved_count} (as separate files)")
    log.info(f"Total words collected: {total_words:,}")
    log.info(f"Saved under: {OUT_DIR}")
    log.info(f"Manifest saved to: {MANIFEST_PATH}")


if __name__ == "__main__":
    main()