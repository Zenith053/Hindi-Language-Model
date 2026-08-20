"""
Hindi Web-Scraping Pipeline -- Manual Data Collection Quota (LMA Project, Model H)
====================================================================================

Collects raw Hindi text from news/archive sites, respecting robots.txt, with
resumable checkpointing and basic cleaning/deduplication -- built to satisfy
the "scraping + cleaning pages you gather yourself" definition of manual
collection in the project brief.

Usage:
    pip install requests trafilatura --break-system-packages
    python hindi_scraper.py --config sources.json --out data/raw

sources.json is a list of:
    {"name": "pib_hindi", "seed_url": "https://pib.gov.in/", "url_pattern": null}

The script:
  1. Reads robots.txt for each seed domain, pulls listed Sitemap: URLs.
  2. Walks sitemap indexes -> per-page sitemaps -> candidate article URLs.
  3. Drops any URL robots.txt disallows, and (optionally) filters by regex.
  4. Extracts main article text with trafilatura (handles boilerplate removal).
  5. Normalizes Unicode (NFC), rejects too-short/non-Devanagari-majority pages,
     dedups by content hash.
  6. Appends to a per-source JSONL shard + a checkpoint file of done URLs, so
     re-running the script resumes instead of re-scraping.
  7. Logs a running character count and a rough token estimate as it goes,
     via logging_setup.get_logger (writes to ../logs/hindi.log and mirrors
     to the terminal, same convention as the maithili scripts).
"""

import argparse
import hashlib
import json
import random
import re
import time
import unicodedata
from pathlib import Path
from urllib.parse import urljoin
from urllib.robotparser import RobotFileParser
from xml.etree import ElementTree as ET

import requests
import trafilatura

from logging_setup import get_logger

log = get_logger("hindi_scraper")

USER_AGENT = "LMA-Project-Research-Bot/1.0 (+academic data collection)"
HEADERS = {"User-Agent": USER_AGENT}
REQUEST_DELAY_RANGE = (1.0, 2.5)  # seconds between requests -- stay polite


def get_robot_parser(domain: str) -> RobotFileParser:
    """Fetch and parse robots.txt for a domain."""
    rp = RobotFileParser()
    rp.set_url(urljoin(domain, "/robots.txt"))  # urljoin resolves relative to domain root
    try:
        rp.read()
    except Exception:  # network/parse errors -> just fall back to an empty (permissive) parser
        pass
    return rp


def fetch(url: str, timeout: int = 15):
    """GET a URL with a polite delay and a small retry budget."""
    time.sleep(random.uniform(*REQUEST_DELAY_RANGE))  # *tuple unpacking as min/max args
    for attempt in range(3):  # simple retry loop
        try:
            r = requests.get(url, headers=HEADERS, timeout=timeout)
            if r.status_code == 200:
                return r.text
        except requests.RequestException:  # swallow network errors and retry
            pass
        time.sleep(2 * (attempt + 1))  # linear backoff between retries
    return None


def discover_sitemaps(robots_txt: str, seed_url: str):
    """Pull Sitemap: entries out of robots.txt; fall back to /sitemap.xml."""
    found = re.findall(r"(?im)^sitemap:\s*(\S+)", robots_txt)  # case-insens./multiline regex
    return found or [urljoin(seed_url, "/sitemap.xml")]


def parse_sitemap(xml_text: str):
    """Return <loc> entries from a sitemap or sitemap-index XML document.
    Namespace-agnostic (matches by local tag name, ignoring the xmlns URI)
    rather than hardcoding the sitemaps.org http:// namespace -- jagran.com's
    sitemaps declare the https:// variant, an exact-string mismatch that
    made ET.findall's namespaced query silently return zero matches."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:  # malformed XML -> treat as no entries
        return []
    return [el.text.strip() for el in root.iter()  # list comprehension over all descendants
            if el.tag.rsplit("}", 1)[-1] == "loc" and el.text]  # strip namespace, match tag name


def collect_article_urls(seed_url: str, url_pattern, max_urls: int):
    """Walk robots.txt -> sitemap(s) -> nested sitemaps -> article URLs."""
    robots_txt = fetch(urljoin(seed_url, "/robots.txt")) or ""
    rp = get_robot_parser(seed_url)
    queue = discover_sitemaps(robots_txt, seed_url)
    seen_sitemaps, article_urls = set(), []  # tuple unpacking for two-var init

    while queue and len(article_urls) < max_urls:
        sm_url = queue.pop(0)
        if sm_url in seen_sitemaps:
            continue
        seen_sitemaps.add(sm_url)
        xml_text = fetch(sm_url)
        if not xml_text:
            continue
        for loc in parse_sitemap(xml_text):
            if loc.endswith(".xml"):
                queue.append(loc)
            elif not url_pattern or re.search(url_pattern, loc):  # optional regex URL filter
                if rp.can_fetch(USER_AGENT, loc):
                    article_urls.append(loc)
            if len(article_urls) >= max_urls:
                break
    return article_urls


def clean_text(raw):
    """Normalize Unicode, tidy whitespace, reject short/non-Devanagari pages."""
    if not raw:
        return None
    text = unicodedata.normalize("NFC", raw)  # canonicalize Unicode composition
    text = re.sub(r"\n{3,}", "\n\n", text).strip()  # collapse 3+ blank lines, chain .strip()
    devanagari_chars = len(re.findall(r"[\u0900-\u097F]", text))  # count Devanagari codepoints
    if len(text) < 200 or devanagari_chars / max(len(text), 1) < 0.5:
        return None
    return text


def load_lines(path: Path):
    return set(path.read_text(encoding="utf-8").splitlines()) if path.exists() else set()  # ternary + chained calls


def scrape_source(name, seed_url, url_pattern, out_dir: Path, max_urls, chars_per_token):
    """Scrape one source end-to-end, resuming from checkpoint files if present."""
    out_dir.mkdir(parents=True, exist_ok=True)  # pathlib: create incl. parents, no error if exists
    shard_path = out_dir / f"{name}.jsonl"  # pathlib '/' operator joins paths
    ckpt_path = out_dir / f"{name}.done_urls.txt"
    hash_path = out_dir / f"{name}.hashes.txt"

    done_urls = load_lines(ckpt_path)
    seen_hashes = load_lines(hash_path)
    # sum() over a generator expression that parses each JSONL line, guarded by a ternary
    total_chars = sum(len(json.loads(l)["text"]) for l in shard_path.read_text(encoding="utf-8").splitlines()) if shard_path.exists() else 0

    log.info(f"[{name}] discovering article URLs...")
    urls = collect_article_urls(seed_url, url_pattern, max_urls)
    log.info(f"[{name}] found {len(urls)} candidate URLs, {len(done_urls)} already done")

    # multiple context managers in one `with`, opened in append mode ("a")
    with shard_path.open("a", encoding="utf-8") as shard_f, \
         ckpt_path.open("a", encoding="utf-8") as ckpt_f, \
         hash_path.open("a", encoding="utf-8") as hash_f:
        for i, url in enumerate(urls):
            if url in done_urls:
                continue
            html = fetch(url)
            if html:
                extracted = trafilatura.extract(html, favor_recall=True)
                text = clean_text(extracted)
                if text:
                    h = hashlib.sha256(text.encode("utf-8")).hexdigest()  # content hash for dedup
                    if h not in seen_hashes:
                        shard_f.write(json.dumps({"url": url, "text": text}, ensure_ascii=False) + "\n")  # ensure_ascii=False keeps Devanagari readable
                        hash_f.write(h + "\n")
                        seen_hashes.add(h)
                        total_chars += len(text)
            ckpt_f.write(url + "\n")
            done_urls.add(url)
            if i % 50 == 0:
                est_tokens = total_chars / chars_per_token
                log.info(f"[{name}] {i}/{len(urls)} urls | ~{total_chars:,} chars | ~{est_tokens:,.0f} est. tokens")

    return total_chars


def main():
    ap = argparse.ArgumentParser(description="Resumable Hindi web scraper for the manual-collection quota.")  # argparse setup
    ap.add_argument("--config", required=True, help="JSON file: list of {name, seed_url, url_pattern}")
    ap.add_argument("--out", default="data/raw", help="Output directory for JSONL shards")
    ap.add_argument("--max-urls-per-source", type=int, default=20000)  # type= coerces CLI string to int
    ap.add_argument("--chars-per-token", type=float, default=3.0,
                     help="Rough estimate for progress printouts only -- swap in your actual "
                          "Phase-1 tokenizer's fertility once it's trained")
    args = ap.parse_args()

    sources = json.loads(Path(args.config).read_text(encoding="utf-8"))  # pathlib read + JSON parse chained
    out_dir = Path(args.out)
    # sum() over a generator expression, calling scrape_source() once per source dict
    grand_total = sum(
        scrape_source(s["name"], s["seed_url"], s.get("url_pattern"), out_dir,
                       args.max_urls_per_source, args.chars_per_token)
        for s in sources
    )
    log.info(f"Total so far: ~{grand_total:,} chars | ~{grand_total / args.chars_per_token:,.0f} estimated tokens")


if __name__ == "__main__":
    main()