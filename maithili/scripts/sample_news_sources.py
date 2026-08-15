"""
Pull a small SAMPLE (~25 recent posts) from each candidate Maithili news
source, for a cheap overlap check against the existing IndicCorpV2 corpus
before committing to any full scrape.

This is deliberately NOT a full scrape -- it is one API request per site,
just enough text to measure content overlap. See check_source_overlap.py
for the comparison step.

All three sites turned out to be WordPress with a reachable REST API, but
not at the same path:
  - esamaad.com          /wp-json/wp/v2/posts      (standard)
  - mppdainik.com        /wp-json/wp/v2/posts      (standard)
  - maithilijindabaad.com  ?rest_route=/wp/v2/posts
        The standard /wp-json/ path is swallowed by a catch-all that
        serves the homepage for every unknown path (so /sitemap.xml and
        /feed/ are unusable too -- they return the homepage HTML). The
        ?rest_route= query form is the documented fallback for sites
        without REST pretty-permalinks, and it works.

IMPORTANT -- sample a date window that matches what you're comparing against.
The "recent" posts of a site are only a fair overlap test if they predate the
corpus you're comparing to. IndicCorpV2 was crawled around 2021-2022, so a
2026 sample cannot overlap it no matter how redundant the site really is.
Use --before to pull an archival window for that comparison:
    myenv/bin/python maithili/scripts/sample_news_sources.py
    myenv/bin/python maithili/scripts/sample_news_sources.py \\
        --before 2022-01-01 --label archive_pre2022

Output layout (works from any cwd -- anchored to ../dataset/samples/):
    ../dataset/samples/<site>/<label>/{sample.txt, meta.jsonl, stats.json}
"""

import argparse
import json
import os
import re
import time

import requests
from bs4 import BeautifulSoup

from logging_setup import get_logger

log = get_logger("sample_news_sources")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_ROOT = os.path.join(SCRIPT_DIR, "..", "dataset", "samples")

SAMPLE_SIZE = 25
REQUEST_DELAY = 1.0  # seconds between requests -- be polite
TIMEOUT = 30

SITES = [
    {"name": "esamaad", "api": "https://esamaad.com/wp-json/wp/v2/posts"},
    {"name": "maithilijindabaad", "api": "https://maithilijindabaad.com/?rest_route=/wp/v2/posts"},
    {"name": "mppdainik", "api": "https://mppdainik.com/wp-json/wp/v2/posts"},
]


def html_to_text(html: str) -> str:
    """content.rendered -> plain text, one line (the corpus files this gets
    compared against are one-document-per-line)."""
    soup = BeautifulSoup(html or "", "html.parser")
    for tag in soup(["script", "style"]):
        tag.decompose()
    text = soup.get_text(separator=" ")
    return re.sub(r"\s+", " ", text).strip()


def sample_site(site: dict, label: str, before: str | None) -> dict:
    name, api = site["name"], site["api"]
    out_dir = os.path.join(OUT_ROOT, name, label)
    os.makedirs(out_dir, exist_ok=True)
    sample_path = os.path.join(out_dir, "sample.txt")
    stats_path = os.path.join(out_dir, "stats.json")

    params = {"per_page": SAMPLE_SIZE}
    if before:
        # WP REST expects ISO 8601; accept a plain date and widen it
        params["before"] = f"{before}T00:00:00"
    log.info(f"[{name}] requesting {SAMPLE_SIZE} posts "
             f"({'before ' + before if before else 'most recent'}) ...")
    resp = requests.get(api, params=params, timeout=TIMEOUT)
    resp.raise_for_status()
    posts = resp.json()
    total_available = resp.headers.get("X-WP-Total")

    records = []
    skipped_empty = 0
    for p in posts:
        text = html_to_text(p.get("content", {}).get("rendered", ""))
        if not text:
            skipped_empty += 1
            continue
        records.append({
            "id": p.get("id"),
            "date": p.get("date"),
            "link": p.get("link"),
            "title": html_to_text(p.get("title", {}).get("rendered", "")),
            "text": text,
        })

    with open(sample_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(r["text"] + "\n")

    # provenance alongside the text, so the sample is traceable to real URLs
    with open(os.path.join(out_dir, "meta.jsonl"), "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps({k: v for k, v in r.items() if k != "text"},
                               ensure_ascii=False) + "\n")

    words = sum(len(r["text"].split()) for r in records)
    dates = sorted(r["date"] for r in records if r.get("date"))
    stats = {
        "source": name,
        "label": label,
        "api": api,
        "before": before,
        "sample_docs": len(records),
        "sample_words": words,
        "skipped_empty_posts": skipped_empty,
        "total_posts_available": int(total_available) if total_available else None,
        "date_range": [dates[0], dates[-1]] if dates else None,
    }
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    log.info(f"[{name}] {len(records)} docs, {words:,} words "
             f"(of {total_available} posts available) -> {sample_path}")
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--before", help="only posts before this date (YYYY-MM-DD)")
    ap.add_argument("--label", default="recent",
                    help="subdirectory name for this sample set")
    args = ap.parse_args()

    all_stats = []
    for site in SITES:
        try:
            all_stats.append(sample_site(site, args.label, args.before))
        except Exception as e:
            log.error(f"[{site['name']}] sampling failed: {e}")
        time.sleep(REQUEST_DELAY)

    log.info(f"--- SAMPLING DONE (label={args.label}) ---")
    for s in all_stats:
        rng = f"{s['date_range'][0][:10]}..{s['date_range'][1][:10]}" if s["date_range"] else "-"
        log.info(f"  {s['source']:<20} {s['sample_docs']:>3} docs  "
                 f"{s['sample_words']:>7,} words  {rng}  "
                 f"(site has {s['total_posts_available']:,} posts)")
    log.info(f"Samples saved under: {OUT_ROOT}")


if __name__ == "__main__":
    main()
