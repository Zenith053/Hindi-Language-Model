"""
Stage 2 of Nepali preprocessing: PII redaction, encoding repair, wrong-script
segment filtering, and source-specific boilerplate stripping -- applied on
top of preprocess_nepali.py's output (nepali/dataset/preprocessed/*.jsonl),
independent of the Hindi side (postprocess_hindi.py). Every source-specific
rule below is grounded in an actual pattern found by sampling stage-1
output (a 2,000-doc-per-source scan for repeated short lines, same method
used for Hindi/Maithili), not guessed:

  - onlinekhabar: "यो पनि पढ्नुहोस" (Nepali for "also read this") is the
    exact analogue of Hindi's "यह भी पढ़ें" related-article link -- 181
    hits in a 2,000-doc sample.
  - nepalpatra: publishes a daily horoscope section ("दैनिक राशिफल") with
    a fixed Sanskrit invocation repeated at the top of every entry --
    "ॐ शान्तिः शान्तिः शान्तिः ॥" / "सर्वे भवन्तु सुखिन: सर्वे सन्तु
    निरामया: ।" / "सर्वे भद्राणि पश्यन्तु मा कश्चिद् दु:ख भाग्भवेत्: ॥" --
    each ~92 times in the same sample.
  - deshsanchar: photo-caption/wire-attribution stamps -- "तस्बिरहरू:"
    ("Photos:"), "तस्बिर: <credit>" ("Photo: <credit>"), and "-रासस।"
    (RSS -- Rastriya Samachar Samiti, Nepal's national news wire) --
    found the same way.
  - wikipedia/wikibooks: "श्रेणी:<category>" lines (confirmed on
    wikipedia_nepali: 59,649 hits across 24,838/27,311 docs -- 90.9%,
    even more prevalent than Hindi's 80%) and a trailing "सन्दर्भ
    सामग्रीहरू" (References materials) section header left empty once
    <ref> content is stripped, same residual-wikitext pattern as
    Hindi/Maithili. Only "सन्दर्भ" itself is used as the truncation
    anchor (confirmed exact match) rather than guessing at Nepali
    equivalents for "external links"/"see also" the way Hindi's
    WIKI_TRUNCATE_RE lists several confirmed Hindi/Maithili phrasings --
    श्रेणी: stripping is the reliable fallback regardless of whether
    truncation catches everything.
  - nepalnews: sampled the same way and came back with dateline patterns
    ("काठमाडौँ।", "चितवन।") as its most-repeated short lines -- these are
    genuine article content (a wire-style location dateline), not
    boilerplate, so no rule was written for them.

Order per document: ftfy encoding repair (drop if unrecoverable) -> PII
redaction -> repeated-line stripping (per-document running header/footer,
same technique as Hindi/Maithili -- mostly dormant here since Nepali has
no page-stamped OCR scans, but kept for pipeline symmetry) -> boilerplate
stripping (source-specific + generic) -> wrong-script *segment* filtering
(drops individual non-Devanagari-majority lines without discarding an
otherwise-fine document) -> re-apply the same length/script floor as
stage 1, since stripping can push a document under it -> hash and
exact-dedup.

This is the corpus's only exact-dedup pass (preprocess_nepali.py no longer
dedups -- see its docstring). Hashing here, after all cleaning, is
strictly better than hashing twice: it catches everything an earlier pass
would have (identical raw docs are still identical post-cleaning) plus
docs that only became identical *because* of stripping.

Needs ftfy (`myenv/bin/pip install ftfy`).

Run with the project venv (works from any cwd):
    myenv/bin/python data_preprocessing/postprocess_nepali.py
"""

import argparse
import hashlib
import json
import os
import re
import time

import ftfy

from nepali_logging_setup import get_logger

log = get_logger("postprocess_nepali")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(SCRIPT_DIR, "..", "nepali", "dataset")
IN_DIR = os.path.join(DATASET_DIR, "preprocessed")
OUT_DIR = os.path.join(DATASET_DIR, "cleaned")

# Collected sources first, same rationale as preprocess_nepali.py: on a
# cross-source duplicate (possible now that boilerplate stripping can make
# two previously-distinct docs identical) the collected copy wins.
SOURCE_NAMES = [
    "wikipedia", "wikibooks", "onlinekhabar", "nepalnews", "nepalpatra", "deshsanchar",
    "sangraha", "indiccorp", "nepali_text_corpus", "iitb",
]

MIN_CHARS = 8
MIN_WORDS = 3
DEVANAGARI_MIN_RATIO = 0.5
# Same floor as Hindi/Maithili -- lowered from an initial 15 after short
# English/foreign fragments were found slipping through under it.
SEGMENT_MIN_CHARS = 6
SEGMENT_DEVANAGARI_MIN_RATIO = 0.3
MAX_REPLACEMENT_CHAR_RATIO = 0.01  # above this, encoding damage is unrecoverable

DEVANAGARI_RE = re.compile(r"[ऀ-ॿ]")
MULTI_SPACE_RE = re.compile(r"[ \t]+")
MULTI_BLANK_RE = re.compile(r"\n{3,}")

EMAIL_RE = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._%+\-]*[A-Za-z0-9])?@[A-Za-z0-9](?:[A-Za-z0-9.\-]*[A-Za-z0-9])?\.[A-Za-z]{2,}")
PHONE_RE = re.compile(
    r"(?<!\d)(?:\+977[\-\s]?)?(?:\+91[\-\s]?)?0?[6-9]\d{4}[\-\s]?\d{5}(?!\d)"  # mobile, optional +977/+91/0
    r"|(?<!\d)0\d{1,3}[\-\s]\d{6,8}(?!\d)"                                    # landline, STD code - number
)

# ---- boilerplate rules -----------------------------------------------
# Every rule fires on a *stripped line* unless noted otherwise.
PURE_URL_RE = re.compile(r"^https?://\S+$")
GENERIC_LINE_RULES = [("regex", PURE_URL_RE)]

RELATED_LINK_RE = re.compile(r"^यो पनि पढ्नुहोस")

HOROSCOPE_INVOCATION_LINES = {
    "ॐ शान्तिः शान्तिः शान्तिः ॥",
    "सर्वे भवन्तु सुखिन: सर्वे सन्तु निरामया: ।",
    "सर्वे भद्राणि पश्यन्तु मा कश्चिद् दु:ख भाग्भवेत्: ॥",
}

PHOTO_CAPTION_EXACT = {"तस्बिरहरू:"}
PHOTO_CAPTION_RE = re.compile(r"^तस्बिर\s*:")
WIRE_ATTRIBUTION_RE = re.compile(r"^-\s*रासस\s*।?$")

WIKI_TRUNCATE_RE = re.compile(r"^सन्दर्भ", re.MULTILINE)
CATEGORY_LINE_RE = re.compile(r"^श्रेणी\s*:")

SOURCE_RULES = {
    "onlinekhabar": {"line_rules": [("regex", RELATED_LINK_RE)]},
    "nepalpatra": {"line_rules": [("exact", HOROSCOPE_INVOCATION_LINES)]},
    "deshsanchar": {
        "line_rules": [
            ("exact", PHOTO_CAPTION_EXACT),
            ("regex", PHOTO_CAPTION_RE),
            ("regex", WIRE_ATTRIBUTION_RE),
        ],
    },
    "wikipedia": {"truncate_at": WIKI_TRUNCATE_RE, "line_rules": [("regex", CATEGORY_LINE_RE)]},
    "wikibooks": {"truncate_at": WIKI_TRUNCATE_RE, "line_rules": [("regex", CATEGORY_LINE_RE)]},
}

# ---- repeated per-document running headers/footers ---------------------
REPEAT_NUMERIC_RE = re.compile(r"\s*[0-9०-९]+\s*")
REPEAT_MIN_LEN = 6
REPEAT_MIN_COUNT = 3


def strip_repeated_lines(text):
    lines = text.split("\n")
    counts = {}
    norms = []
    for raw_line in lines:
        s = raw_line.strip()
        norm = REPEAT_NUMERIC_RE.sub("#", s) if len(s) >= REPEAT_MIN_LEN else None
        norms.append(norm)
        if norm:
            counts[norm] = counts.get(norm, 0) + 1
    kept = []
    dropped = 0
    for raw_line, norm in zip(lines, norms):
        if norm and counts[norm] >= REPEAT_MIN_COUNT:
            dropped += 1
            continue
        kept.append(raw_line)
    return "\n".join(kept), dropped


def repair_encoding(text):
    """ftfy-repair mojibake/HTML-entities/etc. Returns (text, unrecoverable)."""
    fixed = ftfy.fix_text(text)
    if not fixed:
        return None, True
    fffd = fixed.count("�")
    if fffd / max(len(fixed), 1) > MAX_REPLACEMENT_CHAR_RATIO:
        return None, True
    if fffd:
        fixed = fixed.replace("�", "")
    return fixed, False


def redact_pii(text):
    text, n_email = EMAIL_RE.subn("[EMAIL]", text)
    text, n_phone = PHONE_RE.subn("[PHONE]", text)
    return text, n_email, n_phone


def strip_boilerplate(text, source_name):
    text, _ = strip_repeated_lines(text)

    rules = SOURCE_RULES.get(source_name, {})
    truncate = rules.get("truncate_at")
    if truncate:
        m = truncate.search(text)
        if m:
            text = text[: m.start()]

    line_rules = GENERIC_LINE_RULES + rules.get("line_rules", [])
    kept = []
    dropped = 0
    for raw_line in text.split("\n"):
        s = raw_line.strip()
        hit = False
        if s:
            for kind, spec in line_rules:
                if kind == "exact" and s in spec:
                    hit = True
                    break
                if kind == "regex" and spec.search(s):
                    hit = True
                    break
        if hit:
            dropped += 1
            continue
        kept.append(raw_line)
    return "\n".join(kept), dropped


def filter_wrong_script_segments(text):
    kept = []
    dropped = 0
    for raw_line in text.split("\n"):
        s = raw_line.strip()
        if len(s) >= SEGMENT_MIN_CHARS:
            ratio = len(DEVANAGARI_RE.findall(s)) / len(s)
            if ratio < SEGMENT_DEVANAGARI_MIN_RATIO:
                dropped += 1
                continue
        kept.append(raw_line)
    return "\n".join(kept), dropped


def normalize_whitespace(text):
    text = MULTI_SPACE_RE.sub(" ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    return MULTI_BLANK_RE.sub("\n\n", text).strip()


def passes_floor(text):
    if len(text) < MIN_CHARS:
        return False, 0
    words = text.split()
    if len(words) < MIN_WORDS:
        return False, 0
    ratio = len(DEVANAGARI_RE.findall(text)) / max(len(text), 1)
    if ratio < DEVANAGARI_MIN_RATIO:
        return False, 0
    return True, len(words)


def process_source(name, in_path, out_dir, seen_hashes, limit=None):
    out_path = os.path.join(out_dir, f"{name}.jsonl")
    docs_in = docs_kept = 0
    dropped_encoding = dropped_too_short = dropped_dup = 0
    redacted_emails = redacted_phones = 0
    words_kept = 0
    start = time.time()

    with open(in_path, encoding="utf-8") as in_f, open(out_path, "w", encoding="utf-8") as out_f:
        for line in in_f:
            line = line.strip()
            if not line:
                continue
            docs_in += 1
            rec = json.loads(line)
            text = rec["text"]

            text, unrecoverable = repair_encoding(text)
            if unrecoverable:
                dropped_encoding += 1
                continue

            text, n_email, n_phone = redact_pii(text)
            redacted_emails += n_email
            redacted_phones += n_phone

            text, _ = strip_boilerplate(text, name)
            text, _ = filter_wrong_script_segments(text)
            text = normalize_whitespace(text)

            ok, words = passes_floor(text)
            if not ok:
                dropped_too_short += 1
                continue

            digest = hashlib.sha256(text.encode("utf-8")).digest()
            if digest in seen_hashes:
                dropped_dup += 1
                continue
            seen_hashes.add(digest)

            out_rec = {
                "id": docs_kept,
                "source": rec["source"],
                "source_type": rec["source_type"],
                "url": rec.get("url"),
                "words": words,
                "text": text,
            }
            out_f.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
            docs_kept += 1
            words_kept += words

            if docs_in % 200000 == 0:
                log.info(f"[{name}] {docs_in:,} read | {docs_kept:,} kept | {words_kept:,} words so far")
            if limit is not None and docs_in >= limit:
                break

    elapsed = round(time.time() - start, 1)
    log.info(
        f"[{name}] DONE: {docs_in:,} read -> {docs_kept:,} kept "
        f"({dropped_encoding:,} unrecoverable encoding, {dropped_too_short:,} "
        f"too short after stripping, {dropped_dup:,} exact dupes; "
        f"{redacted_emails:,} emails / {redacted_phones:,} phones redacted), "
        f"{words_kept:,} words, {elapsed}s"
    )
    return {
        "source": name,
        "docs_in": docs_in,
        "docs_kept": docs_kept,
        "dropped_unrecoverable_encoding": dropped_encoding,
        "dropped_too_short_after_stripping": dropped_too_short,
        "dropped_exact_dup": dropped_dup,
        "redacted_emails": redacted_emails,
        "redacted_phones": redacted_phones,
        "words_kept": words_kept,
        "elapsed_seconds": elapsed,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int, default=None, help="cap docs read per source (smoke testing only)")
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    seen_hashes = set()
    per_source = []

    for name in SOURCE_NAMES:
        in_path = os.path.join(IN_DIR, f"{name}.jsonl")
        log.info(f"[{name}] starting <- {in_path}")
        per_source.append(process_source(name, in_path, OUT_DIR, seen_hashes, args.limit))

    total_words = sum(s["words_kept"] for s in per_source)
    total_docs_kept = sum(s["docs_kept"] for s in per_source)
    total_docs_in = sum(s["docs_in"] for s in per_source)

    stats = {
        "language": "nepali",
        "stage": "postprocess (PII redaction, encoding repair, wrong-script segment filtering, boilerplate stripping, re-dedup)",
        "sources": per_source,
        "total_docs_in": total_docs_in,
        "total_docs_kept": total_docs_kept,
        "total_words": total_words,
    }
    with open(os.path.join(OUT_DIR, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    log.info("=== NEPALI POSTPROCESSING DONE ===")
    for s in per_source:
        log.info(f"  {s['source']:<20} {s['docs_kept']:>10,} docs  {s['words_kept']:>13,} words")
    log.info(f"  {'TOTAL':<20} {total_docs_kept:>10,} docs  {total_words:>13,} words")
    log.info(f"Output: {OUT_DIR}")


if __name__ == "__main__":
    main()
