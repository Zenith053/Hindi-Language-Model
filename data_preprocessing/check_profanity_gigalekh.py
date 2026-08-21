"""
Scans hindi/dataset/final/gigalekh.jsonl for profanity words listed in
profanity.txt (one word/phrase per line, '#'-prefixed lines and blanks
ignored). Read-only check, not part of the preprocessing pipeline -- it
does not modify gigalekh.jsonl or any pipeline output.

Matching is whole-word: each doc's text is split on whitespace, common
trailing/leading punctuation (।,.!?,:;"'()[]) is stripped from each token,
then compared case-insensitively against the profanity list. This avoids
flagging a clean word that merely contains a profane word as a substring.

Multi-word phrases in profanity.txt are matched as a literal substring of
the doc's text instead (whole-word splitting doesn't apply to phrases).

Writes matches to profanity_hits_gigalekh.jsonl (doc id, matched words,
full text) next to this script, and logs a summary.

Run with the project venv (works from any cwd):
    myenv/bin/python data_preprocessing/check_profanity_gigalekh.py
"""

import json
import os

from hindi_logging_setup import get_logger

log = get_logger("check_profanity_gigalekh")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROFANITY_PATH = os.path.join(SCRIPT_DIR, "profanity.txt")
GIGALEKH_PATH = os.path.join(SCRIPT_DIR, "..", "hindi", "dataset", "final", "gigalekh.jsonl")
OUT_PATH = os.path.join(SCRIPT_DIR, "profanity_hits_gigalekh.jsonl")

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


def main():
    words, phrases = load_profanity_list(PROFANITY_PATH)
    if not words and not phrases:
        log.warning(f"{PROFANITY_PATH} has no words yet -- add some and re-run. Nothing to check.")
        return

    log.info(f"Loaded {len(words)} word(s) and {len(phrases)} phrase(s) from {PROFANITY_PATH}")
    log.info(f"Scanning {GIGALEKH_PATH}")

    total_docs = 0
    flagged_docs = 0
    hits_per_term = {}

    with open(GIGALEKH_PATH, "r", encoding="utf-8") as fin, open(OUT_PATH, "w", encoding="utf-8") as fout:
        for line in fin:
            total_docs += 1
            doc = json.loads(line)
            matched = find_matches(doc.get("text", ""), words, phrases)
            if matched:
                flagged_docs += 1
                for term in matched:
                    hits_per_term[term] = hits_per_term.get(term, 0) + 1
                fout.write(json.dumps({
                    "id": doc.get("id"),
                    "matched_terms": sorted(matched),
                    "text": doc.get("text"),
                }, ensure_ascii=False) + "\n")

    log.info(f"Scanned {total_docs} docs, flagged {flagged_docs} ({flagged_docs / total_docs:.4%})")
    for term, count in sorted(hits_per_term.items(), key=lambda kv: -kv[1]):
        log.info(f"  {term}: {count} doc(s)")
    log.info(f"Flagged docs written to {OUT_PATH}")


if __name__ == "__main__":
    main()
