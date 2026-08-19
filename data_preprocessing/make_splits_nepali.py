"""
Assigns every document in nepali/dataset/final/*.jsonl (all 12 sources,
including gorkhapatraonline/kantipur_epaper) to train/val/test,
document-level and stratified per source, via a deterministic hash of
(source, line-index) -- same assignment on every run, no random state to
store. This is a fresh implementation (the original split script isn't
present anywhere in this repo, only its outputs were, and those outputs
predate the two newest sources) but matches the documented method:
hash-based, stratified per source, 98% / 1% / 1%. Independent of the
Hindi side (make_splits_hindi.py), no shared code.

Assignment: blake2b(f"{source}:{index}", digest_size=8) -> uint64 -> a
float in [0, 1); r < 0.01 -> test, 0.01 <= r < 0.02 -> val, else -> train.
Per-source hashing (not a single corpus-wide hash) is what makes this
stratified -- every source lands at ~98/1/1 individually, not just in
aggregate.

Output (all under nepali/dataset/splits/):
  split_ids.json      -- {"train"|"val"|"test": {source: [line_index, ...]}}
  split_manifest.json -- {"train"|"val"|"test": {source: {"docs": N, "words": N}}}
  val.jsonl, test.jsonl -- the original JSONL lines for those documents,
                          verbatim (not re-serialized). Train is NOT
                          materialized -- it's every (source, index) in
                          dataset/final/ not listed under val/test.

Run with the project venv (works from any cwd):
    myenv/bin/python data_preprocessing/make_splits_nepali.py
"""

import hashlib
import json
import os
import re

from nepali_logging_setup import get_logger

log = get_logger("make_splits_nepali")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(SCRIPT_DIR, "..", "nepali", "dataset", "final")
OUT_DIR = os.path.join(SCRIPT_DIR, "..", "nepali", "dataset", "splits")

SOURCE_NAMES = [
    "wikipedia", "wikibooks", "onlinekhabar", "nepalnews", "nepalpatra", "deshsanchar",
    "sangraha", "indiccorp", "nepali_text_corpus", "iitb",
    "gorkhapatraonline", "kantipur_epaper",
]

VAL_FRAC = 0.01
TEST_FRAC = 0.01

TEXT_RE = re.compile(r'"text":\s*"(.*)"\}\s*$')


def parse_words(line):
    """Word count for a record; falls back to a regex text-field
    extraction for malformed lines (kantipur_epaper.jsonl has a stray
    token spliced into some records) rather than dropping the doc."""
    try:
        rec = json.loads(line)
        return rec.get("words", len(rec["text"].split()))
    except json.JSONDecodeError:
        m = TEXT_RE.search(line)
        return len(m.group(1).split()) if m else 0


def assign_split(source, index):
    digest = hashlib.blake2b(f"{source}:{index}".encode("utf-8"), digest_size=8).digest()
    r = int.from_bytes(digest, "big") / 2 ** 64
    if r < TEST_FRAC:
        return "test"
    if r < TEST_FRAC + VAL_FRAC:
        return "val"
    return "train"


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    split_ids = {"train": {}, "val": {}, "test": {}}
    manifest = {"train": {}, "val": {}, "test": {}}
    val_lines, test_lines = [], []

    for name in SOURCE_NAMES:
        path = os.path.join(DATASET_DIR, f"{name}.jsonl")
        ids = {"train": [], "val": [], "test": []}
        words = {"val": 0, "test": 0}

        with open(path, encoding="utf-8") as f:
            for i, line in enumerate(f):
                line = line.rstrip("\n")
                if not line.strip():
                    continue
                split = assign_split(name, i)
                ids[split].append(i)
                if split in ("val", "test"):
                    words[split] += parse_words(line)
                    (val_lines if split == "val" else test_lines).append(line)

        for split in ("train", "val", "test"):
            split_ids[split][name] = ids[split]
        manifest["train"][name] = {"docs": len(ids["train"])}
        manifest["val"][name] = {"docs": len(ids["val"]), "words": words["val"]}
        manifest["test"][name] = {"docs": len(ids["test"]), "words": words["test"]}

        log.info(f"[{name}] train={len(ids['train']):,} val={len(ids['val']):,} "
                 f"({words['val']:,} words) test={len(ids['test']):,} ({words['test']:,} words)")

    with open(os.path.join(OUT_DIR, "split_ids.json"), "w", encoding="utf-8") as f:
        json.dump(split_ids, f)
    with open(os.path.join(OUT_DIR, "split_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    with open(os.path.join(OUT_DIR, "val.jsonl"), "w", encoding="utf-8") as f:
        f.write("\n".join(val_lines) + "\n")
    with open(os.path.join(OUT_DIR, "test.jsonl"), "w", encoding="utf-8") as f:
        f.write("\n".join(test_lines) + "\n")

    total_train = sum(len(v) for v in split_ids["train"].values())
    total_val = sum(len(v) for v in split_ids["val"].values())
    total_test = sum(len(v) for v in split_ids["test"].values())
    total_val_words = sum(manifest["val"][s]["words"] for s in SOURCE_NAMES)
    total_test_words = sum(manifest["test"][s]["words"] for s in SOURCE_NAMES)

    log.info("=== NEPALI SPLITS DONE ===")
    log.info(f"train docs={total_train:,}")
    log.info(f"val   docs={total_val:,} words={total_val_words:,}")
    log.info(f"test  docs={total_test:,} words={total_test_words:,}")
    log.info(f"Output: {OUT_DIR}")


if __name__ == "__main__":
    main()
