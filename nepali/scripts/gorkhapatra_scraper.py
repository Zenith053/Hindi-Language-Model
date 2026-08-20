"""
Gorkhapatra Online Scraper (LMA Project, Nepali)
=================================================

Collects article text from gorkhapatraonline.com by sweeping numeric article
ids (URLs are https://gorkhapatraonline.com/news/<id>), since the site's
sitemap.xml 404s and there's no listing API. Resumable via a done-ids
checkpoint file, same convention as the other nepali/dataset/collected/*
sources.

NOTE ON ROBOTS.TXT: gorkhapatraonline.com's robots.txt has a dedicated
"BLOCK AI CRAWLERS AND CONTENT SCRAPERS" section disallowing ClaudeBot,
GPTBot, CCBot, PerplexityBot, etc. This script is only to be run under
separate authorization from Gorkhapatra that overrides that block -- it
identifies with an honest, non-impersonating user agent rather than
spoofing a browser or an allowed bot, and still honors the /admin,
/login, /password/, /api/, /search disallows from the default rule.

Usage:
    pip install requests beautifulsoup4 --break-system-packages
    python gorkhapatra_scraper.py --start-id 219001 --count 5000

Output schema (dataset/collected/gorkhapatra/gorkhapatra.jsonl):
    {"id": <int>, "source": "gorkhapatra", "source_type": "collected",
     "words": <int>, "text": <str>}
"""

import argparse
import json
import random
import re
import time
import unicodedata
from pathlib import Path

import requests
from bs4 import BeautifulSoup

from logging_setup import get_logger

log = get_logger("gorkhapatra_scraper")

BASE = "https://gorkhapatraonline.com"
USER_AGENT = "LMA-Project-Research-Bot/1.0 (+academic data collection; authorized)"
HEADERS = {"User-Agent": USER_AGENT}
REQUEST_DELAY_RANGE = (1.0, 2.5)
DISALLOWED_PREFIXES = ("/admin", "/login", "/password/", "/api/", "/search")


def fetch(url: str, timeout: int = 15):
    """GET a URL with a polite delay and a small retry budget. Returns
    (status_code, text) or (None, None) on repeated network failure."""
    time.sleep(random.uniform(*REQUEST_DELAY_RANGE))  # *tuple unpack; random politeness delay
    for attempt in range(3):
        try:
            r = requests.get(url, headers=HEADERS, timeout=timeout)
            if r.status_code == 404:
                return 404, None
            if r.status_code == 200:
                return 200, r.text
        except requests.RequestException:  # catches any network/timeout/HTTP error from requests
            pass
        time.sleep(2 * (attempt + 1))  # simple linear backoff before retrying
    return None, None


def detect_latest_id() -> int:
    """Pull the highest /news/<id> link off the homepage, to default
    --start-id when the caller doesn't pin one."""
    status, html = fetch(BASE + "/")
    if status != 200:
        raise RuntimeError("could not fetch homepage to detect latest article id")
    ids = [int(m) for m in re.findall(r"/news/(\d+)", html)]  # list comp over regex matches
    if not ids:
        raise RuntimeError("no /news/<id> links found on homepage")
    return max(ids)


def extract_article(html: str):
    """Pull title + body text out of a gorkhapatraonline article page.
    The body lives in the single <div class="blog-details"> that has no
    other classes -- the meta/byline blocks reuse "blog-details" too but
    always with extra classes like "meta", so that's the discriminator."""
    soup = BeautifulSoup(html, "html.parser")  # built-in parser, no lxml dependency

    title = None
    og_title = soup.find("meta", property="og:title")  # BS4 attribute-based tag lookup
    if og_title and og_title.get("content"):
        title = og_title["content"].strip()

    body_div = None
    for div in soup.find_all("div", class_="blog-details"):  # class_ avoids clashing with `class` keyword
        classes = div.get("class", [])
        if classes == ["blog-details"]:
            body_div = div
            break

    if body_div is None:
        return title, None

    paragraphs = [p.get_text(" ", strip=True) for p in body_div.find_all("p")]  # list comp over BS4 tags
    text = "\n".join(p for p in paragraphs if p)  # generator expr filtering empty strings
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


def is_disallowed(path: str) -> bool:
    return any(path.startswith(p) for p in DISALLOWED_PREFIXES)  # generator expr short-circuit


def load_ids(path: Path) -> set:
    if not path.exists():
        return set()
    return {int(x) for x in path.read_text(encoding="utf-8").split() if x.strip()}  # set comp


def next_output_id(shard_path: Path) -> int:
    if not shard_path.exists():
        return 0
    with shard_path.open("r", encoding="utf-8") as f:  # context manager auto-closes the file
        return sum(1 for _ in f)  # count lines via generator, without loading them all


def scrape(start_id: int, count: int, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_path = out_dir / "gorkhapatra.jsonl"
    ckpt_path = out_dir / "gorkhapatra.done_ids.txt"

    done_ids = load_ids(ckpt_path)
    next_id = next_output_id(shard_path)
    total_words = 0
    if shard_path.exists():
        with shard_path.open("r", encoding="utf-8") as f:
            total_words = sum(json.loads(line)["words"] for line in f if line.strip())  # parse each JSONL line

    log.info(f"starting sweep from id={start_id} down to {max(start_id - count + 1, 1)}, "
             f"{len(done_ids)} ids already done, next output id={next_id}")

    scraped = 0
    with shard_path.open("a", encoding="utf-8") as shard_f, \
         ckpt_path.open("a", encoding="utf-8") as ckpt_f:  # two context managers via line continuation
        for i, article_id in enumerate(range(start_id, max(start_id - count, 0), -1)):  # descending range
            if article_id in done_ids:
                continue

            path = f"/news/{article_id}"
            if is_disallowed(path):
                ckpt_f.write(f"{article_id}\n")
                done_ids.add(article_id)
                continue

            status, html = fetch(BASE + path)
            if status == 200 and html:
                title, raw_text = extract_article(html)
                text = clean_text(raw_text, title)
                if text:
                    words = len(text.split())
                    shard_f.write(json.dumps({
                        "id": next_id,
                        "source": "gorkhapatra",
                        "source_type": "collected",
                        "words": words,
                        "text": text,
                    }, ensure_ascii=False) + "\n")  # ensure_ascii=False keeps Devanagari unescaped
                    next_id += 1
                    total_words += words
                    scraped += 1

            ckpt_f.write(f"{article_id}\n")
            done_ids.add(article_id)

            if i % 50 == 0:
                log.info(f"[gorkhapatra] {i}/{count} ids swept | {scraped} scraped | "
                         f"~{total_words:,} words")

    log.info(f"[gorkhapatra] done: {scraped} articles scraped, ~{total_words:,} words total")
    return total_words


def main():
    ap = argparse.ArgumentParser(description="Resumable id-sweep scraper for gorkhapatraonline.com.")  # CLI parser setup
    ap.add_argument("--start-id", type=int, default=None,
                     help="Highest article id to start from (default: auto-detect from homepage)")
    ap.add_argument("--count", type=int, default=5000,
                     help="How many ids to sweep, walking downward from --start-id")
    ap.add_argument("--out", default="../dataset/collected/gorkhapatra",
                     help="Output directory for the JSONL shard + checkpoint")
    args = ap.parse_args()  # parses sys.argv into a Namespace

    start_id = args.start_id if args.start_id is not None else detect_latest_id()
    scrape(start_id, args.count, Path(args.out))


if __name__ == "__main__":
    main()
