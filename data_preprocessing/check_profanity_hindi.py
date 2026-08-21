"""
Scans every source in hindi/dataset/final/*.jsonl (all final Hindi corpus
files, skipping stats.json) for profanity words/phrases listed in
profanity.txt (one term per line, '#'-prefixed lines and blanks ignored).
Read-only check, not part of the preprocessing pipeline -- it does not
modify any final corpus file.

Matching is whole-word: each doc's text is split on whitespace, common
trailing/leading punctuation (।,.!?,:;"'()[]) is stripped from each token,
then compared case-insensitively against the profanity list. This avoids
flagging a clean word that merely contains a profane word as a substring.
Multi-word phrases in profanity.txt are matched as a literal substring of
the doc's text instead (whole-word splitting doesn't apply to phrases).

Writes two outputs next to this script:
  - profanity_hits_hindi.jsonl  -- one line per flagged doc, with a
    "source" field added (source, id, matched_terms, text)
  - profanity_stats_hindi.jsonl -- one line per source with aggregate
    stats (source, total_docs, flagged_docs, flagged_pct, hits_per_term),
    plus a final line with source "TOTAL" summing across all sources

Run with the project venv (works from any cwd):
    myenv/bin/python data_preprocessing/check_profanity_hindi.py
"""

import glob
import json
import os

from hindi_logging_setup import get_logger

log = get_logger("check_profanity_hindi")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROFANITY_PATH = os.path.join(SCRIPT_DIR, "profanity.txt")
FINAL_DIR = os.path.join(SCRIPT_DIR, "..", "hindi", "dataset", "final")
HITS_PATH = os.path.join(SCRIPT_DIR, "profanity_hits_hindi.jsonl")
STATS_PATH = os.path.join(SCRIPT_DIR, "profanity_stats_hindi.jsonl")

STRIP_CHARS = "।,.!?:;\"'()[]{}"


def load_profanity_list(path):
    words, phrases = set(), []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            term = line.casefold()
            if " " in term:
                phrases.append(term)
            else:
                words.add(term)
    return words, phrases


def find_matches(text, words, phrases):
    matched = set()
    if words:
        for token in text.split():
            stripped = token.strip(STRIP_CHARS).casefold()
            if stripped in words:
                matched.add(stripped)
    if phrases:
        folded = text.casefold()
        for phrase in phrases:
            if phrase in folded:
                matched.add(phrase)
    return matched


def scan_source(path, words, phrases, fout_hits):
    source = os.path.splitext(os.path.basename(path))[0]
    total_docs = 0
    flagged_docs = 0
    hits_per_term = {}

    with open(path, "r", encoding="utf-8") as fin:
        for line in fin:
            total_docs += 1
            doc = json.loads(line)
            matched = find_matches(doc.get("text", ""), words, phrases)
            if matched:
                flagged_docs += 1
                for term in matched:
                    hits_per_term[term] = hits_per_term.get(term, 0) + 1
                fout_hits.write(json.dumps({
                    "source": source,
                    "id": doc.get("id"),
                    "matched_terms": sorted(matched),
                    "text": doc.get("text"),
                }, ensure_ascii=False) + "\n")

    return {
        "source": source,
        "total_docs": total_docs,
        "flagged_docs": flagged_docs,
        "flagged_pct": round(flagged_docs / total_docs * 100, 4) if total_docs else 0.0,
        "hits_per_term": dict(sorted(hits_per_term.items(), key=lambda kv: -kv[1])),
    }


def main():
    words, phrases = load_profanity_list(PROFANITY_PATH)
    if not words and not phrases:
        log.warning(f"{PROFANITY_PATH} has no words yet -- add some and re-run. Nothing to check.")
        return

    log.info(f"Loaded {len(words)} word(s) and {len(phrases)} phrase(s) from {PROFANITY_PATH}")

    source_paths = sorted(
        p for p in glob.glob(os.path.join(FINAL_DIR, "*.jsonl"))
    )
    log.info(f"Scanning {len(source_paths)} source(s) in {FINAL_DIR}")

    all_stats = []
    with open(HITS_PATH, "w", encoding="utf-8") as fout_hits:
        for path in source_paths:
            source = os.path.splitext(os.path.basename(path))[0]
            log.info(f"  scanning {source}...")
            stats = scan_source(path, words, phrases, fout_hits)
            all_stats.append(stats)
            log.info(
                f"  {source}: {stats['total_docs']} docs, "
                f"{stats['flagged_docs']} flagged ({stats['flagged_pct']}%)"
            )

    total_docs = sum(s["total_docs"] for s in all_stats)
    total_flagged = sum(s["flagged_docs"] for s in all_stats)
    total_hits_per_term = {}
    for s in all_stats:
        for term, count in s["hits_per_term"].items():
            total_hits_per_term[term] = total_hits_per_term.get(term, 0) + count

    all_stats.append({
        "source": "TOTAL",
        "total_docs": total_docs,
        "flagged_docs": total_flagged,
        "flagged_pct": round(total_flagged / total_docs * 100, 4) if total_docs else 0.0,
        "hits_per_term": dict(sorted(total_hits_per_term.items(), key=lambda kv: -kv[1])),
    })

    with open(STATS_PATH, "w", encoding="utf-8") as fout_stats:
        for stats in all_stats:
            fout_stats.write(json.dumps(stats, ensure_ascii=False) + "\n")

    log.info(f"Scanned {total_docs} docs total, flagged {total_flagged} "
              f"({total_flagged / total_docs:.4%})")
    log.info(f"Per-source stats written to {STATS_PATH}")
    log.info(f"Flagged docs written to {HITS_PATH}")


if __name__ == "__main__":
    main()
