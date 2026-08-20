"""
Generic WordPress REST API scraper for Nepali news sites -- onlinekhabar.com,
nepalnews.com, nepalpatra.com, deshsanchar.com, each confirmed live before
being added (several other Nepali outlets that looked promising at a
glance turned out to serve their SPA HTML shell at /wp-json/... instead of
real JSON, or a JS-redirect trick disguised as a 200: ekantipur.com,
ratopati.com, himalkhabar.com, kathmandupost.com, bizmandu.com,
sagarmathatimes.com; merolagani.com is ASP.NET WebForms wearing a
wp-json-shaped URL; nagariknews.nagariknetwork.com's top-level
sitemap.xml is real but every per-page sitemap behind it also serves the
SPA shell). All sources below return real `content.rendered` per post
straight from the **list** endpoint, so a full scrape is paginated list
requests (~1 request per 100 posts), not one request per article -- same
shortcut the old Maithili wp_scraper.py used for mppdainik/maithilijindabaad.
All four are general Nepali news portals -- this covers volume, not
topical diversity.

Each post's HTML body gets a bare BeautifulSoup .get_text() pass -- no
boilerplate-region detection needed, since content.rendered is already
just the article body, not a full page with nav/footer chrome.

WordPress's REST API caps anonymous offset pagination around page 100 at
per_page=100 (a core SQL-OFFSET-performance limit, not site-specific) --
requesting past it returns HTTP 400 (rest_post_invalid_page_number), which
this treats as "no more pages" rather than an error.

Output: dataset/collected/<name>/<name>.jsonl, one {"id","url","title",
"date","text"} record per line. Resumable via a *.done_ids.txt checkpoint
keyed by WP post id (stable and cheaper to track than URLs).

Run with the project venv (works from any cwd):
    myenv/bin/python nepali/scripts/nepali_wp_scraper.py
"""

import argparse
import json
import re
import time
import unicodedata
from pathlib import Path

import requests
from bs4 import BeautifulSoup

from logging_setup import get_logger

log = get_logger("nepali_wp_scraper")

SCRIPT_DIR = Path(__file__).resolve().parent
OUT_ROOT = SCRIPT_DIR / ".." / "dataset" / "collected"

HEADERS = {"User-Agent": "LMA-Project-Research-Bot/1.0 (+academic data collection)"}
REQUEST_TIMEOUT = 20
REQUEST_DELAY = 0.5
MAX_RETRIES = 5
PER_PAGE = 100

SOURCES = [
    {"name": "onlinekhabar", "base": "https://www.onlinekhabar.com"},
    {"name": "nepalnews", "base": "https://nepalnews.com"},
    {"name": "nepalpatra", "base": "https://nepalpatra.com"},
    {"name": "deshsanchar", "base": "https://deshsanchar.com"},
]

DEVANAGARI_RE = re.compile(r"[ऀ-ॿ]")  # regex matches Devanagari Unicode block
MIN_CHARS = 200
DEVANAGARI_MIN_RATIO = 0.5


def html_to_text(html: str) -> str:
    soup = BeautifulSoup(html or "", "html.parser")  # built-in parser, no lxml dependency
    for tag in soup(["script", "style"]):  # soup(...) is shorthand for find_all(...)
        tag.decompose()  # remove tag and its contents from the tree entirely
    text = soup.get_text(separator="\n")
    text = unicodedata.normalize("NFC", text)  # canonicalize Unicode (composed form)
    text = re.sub(r"\n{2,}", "\n", text)  # collapse repeated blank lines
    text = re.sub(r"[ \t]+", " ", text)  # collapse repeated spaces/tabs
    return text.strip()


def clean_text(text):
    if not text or len(text) < MIN_CHARS:
        return None
    devanagari_chars = len(DEVANAGARI_RE.findall(text))  # count Devanagari-script characters
    if devanagari_chars / max(len(text), 1) < DEVANAGARI_MIN_RATIO:
        return None
    return text


def fetch_page(base, page):
    url = f"{base}/wp-json/wp/v2/posts"
    params = {"page": page, "per_page": PER_PAGE}
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = requests.get(url, params=params, headers=HEADERS, timeout=REQUEST_TIMEOUT)  # params -> query string
            if resp.status_code == 400:
                return None  # past the last page
            resp.raise_for_status()  # raises HTTPError on other 4xx/5xx statuses
            return resp.json()  # parse JSON response body
        except requests.RequestException as e:  # catches connection/timeout/HTTP errors
            log.warning(f"  page {page}: attempt {attempt}/{MAX_RETRIES} failed -- {e}")
            time.sleep(3 * attempt)  # linear backoff before retrying
    return None


def load_done_ids(path: Path):
    return set(path.read_text(encoding="utf-8").splitlines()) if path.exists() else set()  # inline conditional expr


def scrape_source(name, base, out_root: Path, max_pages):
    out_dir = out_root / name
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_path = out_dir / f"{name}.jsonl"
    ckpt_path = out_dir / f"{name}.done_ids.txt"

    done_ids = load_done_ids(ckpt_path)
    saved = 0
    total_words = 0

    with shard_path.open("a", encoding="utf-8") as shard_f, ckpt_path.open("a", encoding="utf-8") as ckpt_f:  # two context managers, one line
        page = 1
        while page <= max_pages:
            posts = fetch_page(base, page)
            if not posts:
                break
            for post in posts:
                pid = str(post.get("id"))
                if pid in done_ids:
                    continue
                raw_html = post.get("content", {}).get("rendered", "")  # chained .get() with {} default avoids KeyError
                text = clean_text(html_to_text(raw_html))
                if text:
                    rec = {
                        "id": pid,
                        "url": post.get("link"),
                        "title": html_to_text(post.get("title", {}).get("rendered", "")),
                        "date": post.get("date"),
                        "text": text,
                    }
                    shard_f.write(json.dumps(rec, ensure_ascii=False) + "\n")  # ensure_ascii=False keeps Devanagari unescaped
                    saved += 1
                    total_words += len(text.split())
                ckpt_f.write(pid + "\n")
                done_ids.add(pid)
            log.info(f"[{name}] page {page}/{max_pages} | {saved:,} saved | {total_words:,} words")
            page += 1
            time.sleep(REQUEST_DELAY)

    log.info(f"[{name}] DONE: {saved:,} articles saved, {total_words:,} words")
    return saved, total_words


def main():
    ap = argparse.ArgumentParser(description=__doc__)  # reuse the module docstring as CLI help text
    ap.add_argument("--max-pages", type=int, default=100,
                     help="pages per source (WordPress core caps anonymous offset "
                          "pagination around here regardless of site size)")
    ap.add_argument("--sources", default=None,
                     help="comma-separated subset of source names to run (default: all)")
    args = ap.parse_args()  # parses sys.argv into a Namespace

    sources = SOURCES
    if args.sources:
        wanted = set(args.sources.split(","))
        sources = [s for s in SOURCES if s["name"] in wanted]  # list comp filtering by name

    for s in sources:
        scrape_source(s["name"], s["base"], OUT_ROOT, args.max_pages)


if __name__ == "__main__":
    main()
