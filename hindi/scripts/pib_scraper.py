"""
Full scrape of pib.gov.in's Hindi press-release archive -- standalone (no
shared code with hindi_scraper.py, since PIB needed a totally different
discovery and fetch mechanism from the sitemap-based jagran/bhaskar).

pib.gov.in isn't amenable to the sitemap approach at all: /robots.txt and
/sitemap.xml both redirect to the site's generic "page not available"
error, and the homepage is a JS shell (fetching it directly returns
nothing but a "JavaScript must be enabled" placeholder -- the real content
loads via AJAX/iframes client-side).

Two site-specific things had to be reverse-engineered instead:

1. Article discovery. The real archive listing (Allrel.aspx?reg=48&lang=2
   -- reg=48/lang=2 selects the Hindi edition) is a classic ASP.NET
   WebForms page: Year/Month/Day/Ministry <select> dropdowns that
   __doPostBack on change, not a plain URL you can GET with query params
   (day/month/year passed as query-string params on a GET are silently
   ignored -- confirmed empirically). Getting a month's listing means
   POSTing the *complete* hidden-field set carried forward from the prior
   response (__VIEWSTATE, __VIEWSTATEGENERATOR, __EVENTVALIDATION,
   __EVENTTARGET, plus hydregionid/hydLangid) alongside the desired
   ddlYear/ddlMonth/ddlday(=0 for "All")/ddlMinistry(=0 for "All") values.
   An initial attempt that only carried forward 3 of the 10 hidden fields
   got the site's generic error page back; carrying all 10 fixed it --
   this was a plain incomplete-form-state bug, not the site blocking
   automated POSTs (no bot-management challenge, no different response
   for a scripted vs. browser POST once the form state is complete).
2. Article body. The listing links to PressReleaseDetail.aspx?PRID=N,
   which is itself a JS shell -- the real body loads in an
   <iframe id="...iframepressrealese"> pointed at
   PressReleasePage.aspx?PRID=N. That inner URL is what's actually
   fetched here; it's a plain server-rendered page trafilatura handles
   directly, no JS execution needed.

Output: dataset/collected/WebScrape/pib_hindi.jsonl, one {"url", "text"}
record per line, same shape as jagran.jsonl/bhaskar.jsonl. Resumable via
pib_hindi.done_urls.txt / pib_hindi.hashes.txt checkpoint files, same
convention as hindi_scraper.py.

Run with the project venv (works from any cwd):
    myenv/bin/python hindi/scripts/pib_scraper.py --max-articles 500
"""

import argparse
import datetime
import hashlib
import json
import re
import time
import unicodedata
from pathlib import Path

import requests
import trafilatura

from logging_setup import get_logger

log = get_logger("pib_scraper")

BASE = "https://www.pib.gov.in"
LISTING_URL = f"{BASE}/Allrel.aspx?reg=48&lang=2"  # reg=48/lang=2 = Hindi edition
EARLIEST_YEAR = 2017  # oldest year offered by the site's own ddlYear dropdown

HEADERS = {"User-Agent": "Mozilla/5.0"}
REQUEST_TIMEOUT = 20
REQUEST_DELAY = 1.5  # seconds between requests -- be polite
MAX_RETRIES = 3
RETRY_DELAY = 5

HIDDEN_FIELD_RE = re.compile(r'<input type="hidden" name="([^"]+)" id="[^"]*" value="([^"]*)"')  # scrapes ASP.NET hidden form fields
PRID_RE = re.compile(r"PRID=(\d+)")  # extracts press-release IDs from links


def clean_text(raw):
    """Same filter as hindi_scraper.py's clean_text: normalize Unicode,
    tidy whitespace, reject too-short/non-Devanagari-majority pages."""
    if not raw:
        return None
    text = unicodedata.normalize("NFC", raw)  # canonicalize Unicode composition
    text = re.sub(r"\n{3,}", "\n\n", text).strip()  # collapse 3+ blank lines, chain .strip()
    devanagari_chars = len(re.findall(r"[ऀ-ॿ]", text))  # count Devanagari codepoints
    if len(text) < 200 or devanagari_chars / max(len(text), 1) < 0.5:
        return None
    return text


def fetch(session: requests.Session, url: str, *, method="get", data=None):  # * forces kwargs-only after url
    """GET or POST with a polite delay and a small retry budget."""
    time.sleep(REQUEST_DELAY)
    for attempt in range(1, MAX_RETRIES + 1):  # retry loop with increasing backoff
        try:
            resp = session.request(method, url, headers=HEADERS, data=data, timeout=REQUEST_TIMEOUT)
            resp.raise_for_status()  # raises HTTPError on 4xx/5xx status codes
            return resp.text
        except requests.RequestException as e:
            if attempt == MAX_RETRIES:
                log.warning(f"  request failed after {MAX_RETRIES} attempts: {url} -- {e}")
                return None
            time.sleep(RETRY_DELAY * attempt)  # linear backoff between retries
    return None


def extract_hidden_fields(html: str) -> dict:
    return dict(HIDDEN_FIELD_RE.findall(html))  # regex tuple pairs -> dict via dict()


def discover_month(session: requests.Session, year: int, month: int, prior_html: str):
    """POST the dropdown state for one (year, month) with day/ministry left
    at 'All' (value 0), reusing the hidden-field state from the previous
    response -- ASP.NET rotates __VIEWSTATE/__EVENTVALIDATION on every
    postback, so each request must carry forward the *latest* response's
    fields, not the very first page load's. Returns (prids, response_html);
    response_html feeds the next call so state keeps rotating correctly."""
    fields = extract_hidden_fields(prior_html)
    fields["__EVENTTARGET"] = "ctl00$ContentPlaceHolder1$ddlMonth"
    fields["ctl00$ContentPlaceHolder1$ddlYear"] = str(year)
    fields["ctl00$ContentPlaceHolder1$ddlMonth"] = str(month)
    fields["ctl00$ContentPlaceHolder1$ddlday"] = "0"
    fields["ctl00$ContentPlaceHolder1$ddlMinistry"] = "0"

    html = fetch(session, LISTING_URL, method="post", data=fields)  # simulate the ASP.NET postback
    if html is None:
        return [], prior_html
    prids = sorted(set(PRID_RE.findall(html)), key=int)  # dedupe via set, sort numerically with key=int
    return prids, html


def discover_prids(max_articles: int = None) -> list:
    """Walk months backward from the current one, most-recent-first, down
    to the archive's earliest year (2017, per the site's own ddlYear
    dropdown) -- i.e. the full historical archive, unless max_articles
    caps it short."""
    session = requests.Session()
    html = fetch(session, LISTING_URL)
    if html is None:
        raise RuntimeError("could not load the PIB Hindi listing page")

    today = datetime.date.today()
    all_prids = []
    year, month = today.year, today.month
    while (max_articles is None or len(all_prids) < max_articles) and year >= EARLIEST_YEAR:
        log.info(f"[pib_hindi] discovering {year}-{month:02d} ...")  # :02d zero-pads month to 2 digits
        prids, html = discover_month(session, year, month, html)
        log.info(f"  {year}-{month:02d}: {len(prids)} releases (running total: {len(all_prids) + len(prids)})")
        all_prids.extend(prids)
        month -= 1
        if month == 0:
            month, year = 12, year - 1  # tuple-assign rollover to December of the previous year
    return all_prids[:max_articles] if max_articles is not None else all_prids  # ternary slice cap


def load_lines(path: Path):
    return set(path.read_text(encoding="utf-8").splitlines()) if path.exists() else set()  # ternary + chained calls


def scrape(max_articles, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    name = "pib_hindi"
    shard_path = out_dir / f"{name}.jsonl"
    ckpt_path = out_dir / f"{name}.done_urls.txt"
    hash_path = out_dir / f"{name}.hashes.txt"

    done_urls = load_lines(ckpt_path)
    seen_hashes = load_lines(hash_path)
    # sum() over a generator expression that parses each JSONL line, guarded by a ternary
    total_chars = sum(len(json.loads(l)["text"]) for l in shard_path.read_text(encoding="utf-8").splitlines()) if shard_path.exists() else 0

    prids = discover_prids(max_articles)
    urls = [f"{BASE}/PressReleasePage.aspx?PRID={prid}" for prid in prids]  # list comprehension builds URLs
    log.info(f"[{name}] {len(urls)} candidate URLs, {len(done_urls)} already done")

    session = requests.Session()  # reuse TCP connection across requests
    saved = 0
    # multiple context managers in one `with`, opened in append mode ("a")
    with shard_path.open("a", encoding="utf-8") as shard_f, \
         ckpt_path.open("a", encoding="utf-8") as ckpt_f, \
         hash_path.open("a", encoding="utf-8") as hash_f:
        for i, url in enumerate(urls):
            if url in done_urls:
                continue
            html = fetch(session, url)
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
                        saved += 1
            ckpt_f.write(url + "\n")
            done_urls.add(url)
            if i % 50 == 0:
                log.info(f"[{name}] {i}/{len(urls)} urls | {saved} saved | ~{total_chars:,} chars")

    log.info(f"[{name}] DONE: {saved} articles saved, ~{total_chars:,} chars")
    log.info(f"[{name}] saved to: {shard_path}")
    return total_chars


def main():
    ap = argparse.ArgumentParser(description=__doc__)  # argparse setup; reuses module docstring as help text
    ap.add_argument("--max-articles", type=int, default=None,
                     help="Cap on articles to fetch (default: none -- full archive back to 2017)")
    ap.add_argument("--out", default=None,
                     help="Output directory (default: ../dataset/collected/WebScrape)")
    args = ap.parse_args()

    script_dir = Path(__file__).resolve().parent  # resolve() makes __file__ absolute before taking parent
    out_dir = Path(args.out) if args.out else script_dir / ".." / "dataset" / "collected" / "WebScrape"  # ternary + pathlib '/' chaining

    scrape(args.max_articles, out_dir)


if __name__ == "__main__":
    main()
