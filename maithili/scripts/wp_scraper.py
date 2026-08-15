"""
Shared WordPress REST API full-scrape core, used by both mppdainik.com and
maithilijindabaad.com -- they're both WordPress and the scraping logic is
identical, only the API base URL and per-site cutoff differ (see the two
thin entrypoint scripts).

Key efficiency note: the /wp/v2/posts LIST endpoint already returns full
content.rendered per post, so a full scrape is paginated list requests
(~1 request per 100 posts), not one request per article. mppdainik's
3,818 posts since 2024-09-01 is ~39 requests; maithilijindabaad's 592 is
~6. This is why the whole job runs in minutes, not the hours a
per-article-page scrape would need.

Output layout matches the archive_books/navmithila convention: each
source is a curated collection under dataset/collected/<source>/, one
file per article (not merged), plus a manifest.csv (provenance: id, date,
url, filename, words, status) and a stats.json summary.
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
PER_PAGE = 100
MAX_RETRIES = 5
RETRY_DELAY = 5  # seconds; doubles each attempt


def _get_with_retry(api, params, log):
    """A transient failure (DNS blip, connection reset) shouldn't crash a
    multi-hundred-page scrape and lose everything fetched so far."""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            return requests.get(api, params=params, timeout=TIMEOUT)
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


def post_filename(post: dict) -> str:
    date = (post.get("date") or "")[:10]
    slug = re.sub(r"[^\w\-]", "_", post.get("slug") or "") or "untitled"
    return f"{date}_{post['id']}_{slug}.txt"


def iter_posts(api: str, after: str, log):
    """Yield every post (dict, full REST fields including content.rendered)
    published after `after` (YYYY-MM-DD), oldest-first, paginating the
    list endpoint. Handles both ways WP signals "past the last page"
    (an empty array, or an HTTP 400) since behavior varies by site/plugin
    config."""
    page = 1
    while True:
        params = {
            "after": f"{after}T00:00:00",
            "per_page": PER_PAGE,
            "page": page,
            "orderby": "date",
            "order": "asc",
        }
        resp = _get_with_retry(api, params, log)
        if resp.status_code == 400:
            break
        resp.raise_for_status()
        posts = resp.json()
        if not posts:
            break

        yield from posts

        total_pages = resp.headers.get("X-WP-TotalPages")
        log.info(f"  page {page}" + (f"/{total_pages}" if total_pages else "")
                 + f" ({len(posts)} posts)")
        if total_pages and page >= int(total_pages):
            break
        page += 1
        time.sleep(REQUEST_DELAY)


def scrape_source(name: str, api: str, after: str, out_root: str, log,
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

    log.info(f"[{name}] scraping posts after {after} from {api} ...")

    with open(manifest_path, "w", newline="", encoding="utf-8") as man_f:
        writer = csv.writer(man_f)
        writer.writerow(["id", "date", "url", "filename", "words", "status"])

        for post in iter_posts(api, after, log):
            pid = post.get("id")
            date = post.get("date", "")
            url = post.get("link", "")
            fname = post_filename(post)
            out_path = os.path.join(out_dir, fname)

            if os.path.exists(out_path):
                words = len(open(out_path, encoding="utf-8").read().split())
                total_words += words
                saved += 1
                skipped_existing += 1
                writer.writerow([pid, date, url, fname, words, "ok"])
                continue

            try:
                text = html_to_text(post.get("content", {}).get("rendered", ""))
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
        "api": api,
        "after": after,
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
