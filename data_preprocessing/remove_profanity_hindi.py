"""
Removes every doc matching a profanity.txt term from all sources in
hindi/dataset/final/*.jsonl (skips stats.json), overwriting each file in
place. Before touching anything, backs up the current hindi/dataset/final/
directory to hindi/dataset/final_backup/ (aborts if that backup dir
already exists, so a prior backup is never silently clobbered).

Matching is identical to check_profanity_hindi.py: whole-word for single
terms (token split on whitespace, common punctuation stripped, casefold
compare), substring for multi-word phrases.

Writes data_preprocessing/profanity_removed_stats_hindi.jsonl -- one line
per source (total_docs, removed_docs, kept_docs, removed_pct,
hits_per_term counting which terms caused a removal), plus a final
"TOTAL" line.

Run with the project venv (works from any cwd):
    myenv/bin/python data_preprocessing/remove_profanity_hindi.py
"""

import glob
import json
import os
import shutil

from hindi_logging_setup import get_logger

log = get_logger("remove_profanity_hindi")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROFANITY_PATH = os.path.join(SCRIPT_DIR, "profanity.txt")
FINAL_DIR = os.path.join(SCRIPT_DIR, "..", "hindi", "dataset", "final")
BACKUP_DIR = os.path.join(SCRIPT_DIR, "..", "hindi", "dataset", "final_backup")
STATS_PATH = os.path.join(SCRIPT_DIR, "profanity_removed_stats_hindi.jsonl")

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


def filter_source(path, words, phrases):
    source = os.path.splitext(os.path.basename(path))[0]
    total_docs = 0
    removed_docs = 0
    hits_per_term = {}

    tmp_path = path + ".tmp"
    with open(path, "r", encoding="utf-8") as fin, open(tmp_path, "w", encoding="utf-8") as fout:
        for line in fin:
            total_docs += 1
            doc = json.loads(line)
            matched = find_matches(doc.get("text", ""), words, phrases)
            if matched:
                removed_docs += 1
                for term in matched:
                    hits_per_term[term] = hits_per_term.get(term, 0) + 1
            else:
                fout.write(line)

    os.replace(tmp_path, path)

    return {
        "source": source,
        "total_docs": total_docs,
        "removed_docs": removed_docs,
        "kept_docs": total_docs - removed_docs,
        "removed_pct": round(removed_docs / total_docs * 100, 4) if total_docs else 0.0,
        "hits_per_term": dict(sorted(hits_per_term.items(), key=lambda kv: -kv[1])),
    }


def main():
    words, phrases = load_profanity_list(PROFANITY_PATH)
    if not words and not phrases:
        log.warning(f"{PROFANITY_PATH} has no words yet -- add some and re-run. Nothing to remove.")
        return

    if os.path.exists(BACKUP_DIR):
        log.error(f"{BACKUP_DIR} already exists -- refusing to overwrite an existing backup. "
                  f"Move/remove it first if you want a fresh backup.")
        return

    log.info(f"Backing up {FINAL_DIR} -> {BACKUP_DIR}")
    shutil.copytree(FINAL_DIR, BACKUP_DIR)

    log.info(f"Loaded {len(words)} word(s) and {len(phrases)} phrase(s) from {PROFANITY_PATH}")

    source_paths = sorted(glob.glob(os.path.join(FINAL_DIR, "*.jsonl")))
    log.info(f"Filtering {len(source_paths)} source(s) in {FINAL_DIR}")

    all_stats = []
    for path in source_paths:
        source = os.path.splitext(os.path.basename(path))[0]
        log.info(f"  filtering {source}...")
        stats = filter_source(path, words, phrases)
        all_stats.append(stats)
        log.info(
            f"  {source}: {stats['total_docs']} docs, "
            f"{stats['removed_docs']} removed ({stats['removed_pct']}%), "
            f"{stats['kept_docs']} kept"
        )

    total_docs = sum(s["total_docs"] for s in all_stats)
    total_removed = sum(s["removed_docs"] for s in all_stats)
    total_hits_per_term = {}
    for s in all_stats:
        for term, count in s["hits_per_term"].items():
            total_hits_per_term[term] = total_hits_per_term.get(term, 0) + count

    all_stats.append({
        "source": "TOTAL",
        "total_docs": total_docs,
        "removed_docs": total_removed,
        "kept_docs": total_docs - total_removed,
        "removed_pct": round(total_removed / total_docs * 100, 4) if total_docs else 0.0,
        "hits_per_term": dict(sorted(total_hits_per_term.items(), key=lambda kv: -kv[1])),
    })

    with open(STATS_PATH, "w", encoding="utf-8") as fout_stats:
        for stats in all_stats:
            fout_stats.write(json.dumps(stats, ensure_ascii=False) + "\n")

    log.info(f"Removed {total_removed} of {total_docs} docs total "
              f"({total_removed / total_docs:.4%}) across {FINAL_DIR}")
    log.info(f"Original files backed up to {BACKUP_DIR}")
    log.info(f"Removal stats written to {STATS_PATH}")


if __name__ == "__main__":
    main()
