"""
Strips leftover extraction/markup artifacts from the `text` field of every
doc in hindi/dataset/final/*.jsonl (skips stats.json), overwriting each
file in place. Runs after profanity removal (remove_profanity_hindi.py) --
this pass edits text within docs rather than dropping whole docs.

Before touching anything, backs up the current hindi/dataset/final/
directory to hindi/dataset/final_backup_pre_textcleanup/ (aborts if that
backup dir already exists, so a prior backup is never silently clobbered).

Patterns cleaned, in order:
  1. <ref>...</ref> / <ref .../>       Wikipedia inline citation tags -- removed
  2. [[श्रेणी:...]] / [[चित्र:...]] /   Category and file/image wikilinks --
     [[File:...]] / [[Category:...]]    removed (not prose, just tags)
  3. {{...}}                            Wiki templates (infoboxes, citation
                                         templates, quote-formatting) -- removed
  4. [[target]] / [[target|display]]    Remaining wikilinks -- unwrapped to
                                         plain text (display text if piped,
                                         else target text), brackets dropped
  5. ==Header==, ===Header===, etc.     Section headings -- unwrapped to
                                         plain header text, = markers dropped
  6. [12], [3]                          Numeric footnote/citation markers --
                                         removed
  7. http(s)://... and www....          Raw URLs -- removed
  8. Runs of ---, ***, ...., ____,      Separator/artifact symbol runs --
     ====, ###, ~~~                     collapsed to a single space

After cleanup, runs of blank space/newlines are collapsed and the doc's
`words` field is recomputed from the cleaned text. A doc that becomes
empty/whitespace-only after cleanup is dropped entirely (counted as
"emptied" in stats, not silently kept as an empty string).

Writes data_preprocessing/text_cleanup_stats_hindi.jsonl -- one line per
source (total_docs, modified_docs, emptied_docs, kept_docs, and a
breakdown of how many pattern instances of each kind were removed), plus
a final "TOTAL" line.

Run with the project venv (works from any cwd):
    myenv/bin/python data_preprocessing/text_cleanup_hindi.py
"""

import glob
import json
import os
import re
import shutil

from hindi_logging_setup import get_logger

log = get_logger("text_cleanup_hindi")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FINAL_DIR = os.path.join(SCRIPT_DIR, "..", "hindi", "dataset", "final")
BACKUP_DIR = os.path.join(SCRIPT_DIR, "..", "hindi", "dataset", "final_backup_pre_textcleanup")
STATS_PATH = os.path.join(SCRIPT_DIR, "text_cleanup_stats_hindi.jsonl")

REF_BLOCK_RE = re.compile(r"<ref[^>]*>.*?</ref>", re.DOTALL | re.IGNORECASE)
REF_SELFCLOSE_RE = re.compile(r"<ref[^>]*/>", re.IGNORECASE)
CATEGORY_FILE_RE = re.compile(r"\[\[\s*(?:श्रेणी|चित्र|फ़ाइल|File|Category|Image)\s*:[^\]]*\]\]", re.IGNORECASE)
TEMPLATE_RE = re.compile(r"\{\{.*?\}\}", re.DOTALL)
WIKILINK_RE = re.compile(r"\[\[([^\]]*)\]\]")
HEADER_RE = re.compile(r"={2,}\s*([^=\n]+?)\s*={2,}")
FOOTNOTE_RE = re.compile(r"\[\d{1,3}\]")
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
SYMBOL_RUN_RES = {
    "dash_runs": re.compile(r"-{3,}"),
    "asterisk_runs": re.compile(r"\*{2,}"),
    "dot_runs": re.compile(r"\.{4,}"),
    "underscore_runs": re.compile(r"_{4,}"),
    "equals_runs": re.compile(r"={4,}"),
    "hash_runs": re.compile(r"#{3,}"),
    "tilde_runs": re.compile(r"~{3,}"),
}
WHITESPACE_RUN_RE = re.compile(r"[ \t]{2,}")
BLANK_LINE_RUN_RE = re.compile(r"\n{3,}")


def wikilink_repl(m):
    content = m.group(1)
    return content.rsplit("|", 1)[-1] if "|" in content else content


def header_repl(m):
    return m.group(1)


def clean_text(text):
    counts = {}

    text, n = REF_BLOCK_RE.subn("", text)
    counts["ref_tags"] = n
    text, n = REF_SELFCLOSE_RE.subn("", text)
    counts["ref_tags"] += n

    text, n = CATEGORY_FILE_RE.subn("", text)
    counts["category_file_links"] = n

    text, n = TEMPLATE_RE.subn("", text)
    counts["wiki_templates"] = n

    text, n = WIKILINK_RE.subn(wikilink_repl, text)
    counts["wiki_links"] = n

    text, n = HEADER_RE.subn(header_repl, text)
    counts["wiki_headers"] = n

    text, n = FOOTNOTE_RE.subn("", text)
    counts["footnote_markers"] = n

    text, n = URL_RE.subn("", text)
    counts["urls"] = n

    for name, pattern in SYMBOL_RUN_RES.items():
        text, n = pattern.subn(" ", text)
        counts[name] = n

    text = WHITESPACE_RUN_RE.sub(" ", text)
    text = BLANK_LINE_RUN_RE.sub("\n\n", text)
    text = text.strip()

    return text, counts


def clean_source(path):
    source = os.path.splitext(os.path.basename(path))[0]
    total_docs = 0
    modified_docs = 0
    emptied_docs = 0
    total_counts = {}

    tmp_path = path + ".tmp"
    with open(path, "r", encoding="utf-8") as fin, open(tmp_path, "w", encoding="utf-8") as fout:
        for line in fin:
            total_docs += 1
            doc = json.loads(line)
            original_text = doc.get("text", "")
            cleaned_text, counts = clean_text(original_text)

            if cleaned_text != original_text:
                modified_docs += 1
                for name, n in counts.items():
                    if n:
                        total_counts[name] = total_counts.get(name, 0) + n

            if not cleaned_text:
                emptied_docs += 1
                continue

            doc["text"] = cleaned_text
            doc["words"] = len(cleaned_text.split())
            fout.write(json.dumps(doc, ensure_ascii=False) + "\n")

    os.replace(tmp_path, path)

    return {
        "source": source,
        "total_docs": total_docs,
        "modified_docs": modified_docs,
        "emptied_docs": emptied_docs,
        "kept_docs": total_docs - emptied_docs,
        "pattern_counts": dict(sorted(total_counts.items(), key=lambda kv: -kv[1])),
    }


def main():
    if os.path.exists(BACKUP_DIR):
        log.error(f"{BACKUP_DIR} already exists -- refusing to overwrite an existing backup. "
                  f"Move/remove it first if you want a fresh backup.")
        return

    log.info(f"Backing up {FINAL_DIR} -> {BACKUP_DIR}")
    shutil.copytree(FINAL_DIR, BACKUP_DIR)

    source_paths = sorted(glob.glob(os.path.join(FINAL_DIR, "*.jsonl")))
    log.info(f"Cleaning {len(source_paths)} source(s) in {FINAL_DIR}")

    all_stats = []
    for path in source_paths:
        source = os.path.splitext(os.path.basename(path))[0]
        log.info(f"  cleaning {source}...")
        stats = clean_source(path)
        all_stats.append(stats)
        log.info(
            f"  {source}: {stats['total_docs']} docs, "
            f"{stats['modified_docs']} modified, "
            f"{stats['emptied_docs']} emptied/dropped, "
            f"{stats['kept_docs']} kept"
        )

    total_docs = sum(s["total_docs"] for s in all_stats)
    total_modified = sum(s["modified_docs"] for s in all_stats)
    total_emptied = sum(s["emptied_docs"] for s in all_stats)
    total_pattern_counts = {}
    for s in all_stats:
        for name, n in s["pattern_counts"].items():
            total_pattern_counts[name] = total_pattern_counts.get(name, 0) + n

    all_stats.append({
        "source": "TOTAL",
        "total_docs": total_docs,
        "modified_docs": total_modified,
        "emptied_docs": total_emptied,
        "kept_docs": total_docs - total_emptied,
        "pattern_counts": dict(sorted(total_pattern_counts.items(), key=lambda kv: -kv[1])),
    })

    with open(STATS_PATH, "w", encoding="utf-8") as fout_stats:
        for stats in all_stats:
            fout_stats.write(json.dumps(stats, ensure_ascii=False) + "\n")

    log.info(f"Modified {total_modified} of {total_docs} docs total, "
              f"dropped {total_emptied} that became empty")
    log.info(f"Original files backed up to {BACKUP_DIR}")
    log.info(f"Cleanup stats written to {STATS_PATH}")


if __name__ == "__main__":
    main()
