"""
Kantipur (ekantipur.com) Scraper (LMA Project, Nepali)
=======================================================

Collects article text from ekantipur.com's regular news site (NOT the
paywalled epaper.ekantipur.com digital-replica reader, which sits behind a
login and is out of scope). ekantipur.com's own sitemap.xml is a JS-shell
page rather than real XML, and article URLs are per-category/date/slug
(https://ekantipur.com/<category>/<yyyy>/<mm>/<dd>/<slug>.html) rather than
sequential ids, so this crawls outward from a set of category listing pages
instead of sweeping ids the way gorkhapatra_scraper.py does.

robots.txt for ekantipur.com has no Disallow rules and no explicit AI
content-signal grant or restriction (see the file's own comments), so
nothing here is worked around.

Usage:
    pip install requests beautifulsoup4 --break-system-packages
    python kantipur_scraper.py --max-articles 5000

Output schema (dataset/collected/kantipur/kantipur.jsonl):
    {"id": <int>, "source": "kantipur", "source_type": "collected",
     "words": <int>, "text": <str>}
"""

import argparse
import json
import random
import re
import time
import unicodedata
from pathlib import Path
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup

from logging_setup import get_logger

log = get_logger("kantipur_scraper")

BASE = "https://ekantipur.com"
USER_AGENT = "LMA-Project-Research-Bot/1.0 (+academic data collection)"
HEADERS = {"User-Agent": USER_AGENT}
REQUEST_DELAY_RANGE = (1.0, 2.5)

CATEGORIES = [
    "news", "politics", "business", "market", "health", "technology",
    "sports", "entertainment", "opinion", "feature", "diaspora",
    "bagmati-pradesh", "gandaki-pradesh", "karnali-pradesh",
]

ARTICLE_URL_RE = re.compile(  # matches category/date/slug article URLs
    r"https://ekantipur\.com/[a-z-]+/\d{4}/\d{2}/\d{2}/[^\"'\s]+\.html"
)


def fetch(url: str, timeout: int = 15):
    """GET a URL with a polite delay and a small retry budget."""
    time.sleep(random.uniform(*REQUEST_DELAY_RANGE))  # *tuple unpack; random politeness delay
    for attempt in range(3):
        try:
            r = requests.get(url, headers=HEADERS, timeout=timeout)
            if r.status_code == 200:
                return r.text
        except requests.RequestException:  # catches any network/timeout/HTTP error from requests
            pass
        time.sleep(2 * (attempt + 1))  # simple linear backoff before retrying
    return None


def collect_article_urls(max_urls: int):
    """Walk the fixed category listing pages, pulling out article links.
    No confirmed pagination mechanism was found on ekantipur.com's category
    pages (no ?page=N or /page/N links in the served HTML), so this reads
    whatever the listing page itself renders per category -- rerun the
    script across days to pick up newly published articles."""
    urls, seen = [], set()
    for category in CATEGORIES:
        if len(urls) >= max_urls:
            break
        html = fetch(f"{BASE}/{category}")
        if not html:
            continue
        for m in ARTICLE_URL_RE.finditer(html):  # iterate over all regex matches lazily
            url = m.group(0)
            if url not in seen:
                seen.add(url)
                urls.append(url)
        log.info(f"[kantipur] category={category}: {len(seen)} unique article urls so far")
    return urls[:max_urls]


def extract_article(html: str):
    """Pull title + body text out of an ekantipur.com article page. The
    body lives in <section class="news-section-wrap-story"><div
    class="news-inner-wrapper">...<p>...</p></div></section> -- the rest
    of the server-rendered HTML is nav/share-button/related-article
    boilerplate. Paragraph text comes back as numeric HTML entities
    (e.g. &#2325;), which BeautifulSoup decodes automatically."""
    soup = BeautifulSoup(html, "html.parser")  # built-in parser, no lxml dependency

    title = None
    og_title = soup.find("meta", property="og:title")  # BS4 attribute-based tag lookup
    if og_title and og_title.get("content"):
        title = og_title["content"].strip()

    wrapper = soup.find("div", class_="news-inner-wrapper")  # class_ avoids clashing with `class` keyword
    if wrapper is None:
        return title, None

    paragraphs = [p.get_text(" ", strip=True) for p in wrapper.find_all("p")]  # list comp over BS4 tags
    text = "\n".join(p for p in paragraphs if p)
    return title, text


def clean_text(raw, title):
    """Normalize Unicode, prepend title, tidy whitespace, reject
    too-short/non-Devanagari-majority pages."""
    if not raw:
        return None
    combined = f"{title}\n{raw}" if title else raw
    text = unicodedata.normalize("NFC", combined)  # canonicalize Unicode (composed form)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()  # collapse 3+ blank lines to one
    devanagari_chars = len(re.findall(r"[ऀ-ॿ]", text))  # regex matches Devanagari Unicode block
    if len(text) < 200 or devanagari_chars / max(len(text), 1) < 0.5:
        return None
    return text


def load_lines(path: Path) -> set:
    return set(path.read_text(encoding="utf-8").splitlines()) if path.exists() else set()  # inline conditional expr


def next_output_id(shard_path: Path) -> int:
    if not shard_path.exists():
        return 0
    with shard_path.open("r", encoding="utf-8") as f:  # context manager auto-closes the file
        return sum(1 for _ in f)  # count lines via generator, without loading them all


def scrape(max_articles: int, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_path = out_dir / "kantipur.jsonl"
    ckpt_path = out_dir / "kantipur.done_urls.txt"

    done_urls = load_lines(ckpt_path)
    next_id = next_output_id(shard_path)
    total_words = 0
    if shard_path.exists():
        with shard_path.open("r", encoding="utf-8") as f:
            total_words = sum(json.loads(line)["words"] for line in f if line.strip())  # parse each JSONL line

    log.info(f"[kantipur] discovering article urls (up to {max_articles})...")
    urls = collect_article_urls(max_articles)
    log.info(f"[kantipur] found {len(urls)} candidate urls, {len(done_urls)} already done")

    scraped = 0
    with shard_path.open("a", encoding="utf-8") as shard_f, \
         ckpt_path.open("a", encoding="utf-8") as ckpt_f:  # two context managers via line continuation
        for i, url in enumerate(urls):
            if url in done_urls:
                continue

            html = fetch(url)
            if html:
                title, raw_text = extract_article(html)
                text = clean_text(raw_text, title)
                if text:
                    words = len(text.split())
                    shard_f.write(json.dumps({
                        "id": next_id,
                        "source": "kantipur",
                        "source_type": "collected",
                        "words": words,
                        "text": text,
                    }, ensure_ascii=False) + "\n")  # ensure_ascii=False keeps Devanagari unescaped
                    next_id += 1
                    total_words += words
                    scraped += 1

            ckpt_f.write(url + "\n")
            done_urls.add(url)

            if i % 50 == 0:
                log.info(f"[kantipur] {i}/{len(urls)} urls | {scraped} scraped | "
                         f"~{total_words:,} words")

    log.info(f"[kantipur] done: {scraped} articles scraped, ~{total_words:,} words total")
    return total_words


def main():
    ap = argparse.ArgumentParser(description="Resumable category-crawl scraper for ekantipur.com.")  # CLI parser setup
    ap.add_argument("--max-articles", type=int, default=5000,
                     help="Max candidate article urls to discover across all categories")
    ap.add_argument("--out", default="../dataset/collected/kantipur",
                     help="Output directory for the JSONL shard + checkpoint")
    args = ap.parse_args()  # parses sys.argv into a Namespace

    scrape(args.max_articles, Path(args.out))


if __name__ == "__main__":
    main()
