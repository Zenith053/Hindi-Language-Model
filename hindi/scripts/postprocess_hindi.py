"""
Stage 2 of Hindi preprocessing: PII redaction, encoding repair, wrong-script
segment filtering, and source-specific boilerplate stripping -- applied on
top of preprocess_hindi.py's output (dataset/preprocessed_partial/*.jsonl),
independent of the Maithili side (postprocess_maithili.py). Every rule
below is grounded in an actual pattern found by sampling the stage-1
output, not guessed:

  - PII: an email + phone number were found on an archive.org book's cover
    page during the Maithili side's design (this script's Hindi sources
    don't have that specific case, but PIB press releases carry contact
    details in the same way, so the same regex pass runs here too).
  - Encoding: a literal mojibake hit was found in pib_hindi -- a PIB
    listing URL fragment "reg=48&lang=2" came back as "reg=48®=2" ('&'
    decoded as '®'), confirming real corruption exists in this corpus, not
    just a theoretical risk.
  - Boilerplate: pib_hindi's per-release footer -- "(रिलीज़ आईडी: N)
    आगंतुक पटल : N" (present in 3,805/3,895 docs), a same-release
    other-language-editions list ("इस विज्ञप्ति को इन भाषाओं में पढ़ें:",
    608/3,895 docs), the "***" separator, PDF/PIB-Research nav lines, and
    the PK/KC/-style release-officer initials line -- and jagran/bhaskar's
    "यह भी पढ़ें- <headline>" inline related-article links (155 hits in
    116/500 jagran docs, 1 in bhaskar) were all found by sampling doc
    tails. wikipedia's "श्रेणी:<category>" lines (113,470/141,528 docs)
    and trailing सन्दर्भ/बाह्य कड़ियाँ/इत्यादि section headers left empty
    once mwparserfromhell's own <ref> stripping removed their content are
    from the same sampling pass.

Order per document: ftfy encoding repair (drop if unrecoverable) -> PII
redaction -> repeated-line stripping (catches a per-document running
header/footer without needing its exact text -- see
strip_repeated_lines(); mostly dormant for Hindi's sources, which don't
have Maithili archive_books' page-stamped OCR scans, but kept here so
both languages' pipelines have the same capability) -> boilerplate
stripping (source-specific + generic) -> wrong-script *segment* filtering
(drops individual non-Devanagari-majority lines -- e.g. leftover English
nav text -- without discarding an otherwise-fine document) -> re-apply the
same length/script floor as stage 1, since stripping can push a document
under it -> re-hash and re-dedup (exact only, same as stage 1; a doc that
only became identical to another after stripping wouldn't have been
caught by stage 1's hashes).

Needs ftfy (`myenv/bin/pip install ftfy`).

Run with the project venv (works from any cwd):
    myenv/bin/python hindi/scripts/postprocess_hindi.py
"""

import argparse
import hashlib
import json
import os
import re
import time

import ftfy

from logging_setup import get_logger

log = get_logger("postprocess_hindi")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(SCRIPT_DIR, "..", "dataset")
IN_DIR = os.path.join(DATASET_DIR, "preprocessed_partial")
OUT_DIR = os.path.join(DATASET_DIR, "cleaned")

# Collected sources first, same rationale as preprocess_hindi.py: on a
# cross-source duplicate (possible now that boilerplate stripping can make
# two previously-distinct docs identical) the collected copy wins.
SOURCE_NAMES = ["wikipedia", "pib_hindi", "jagran", "bhaskar", "gigalekh", "indiccorp", "iitb"]

MIN_CHARS = 8
MIN_WORDS = 3
DEVANAGARI_MIN_RATIO = 0.5
# Lowered from an earlier 15: on the Maithili side, short English/foreign
# fragments like "and culture." (12 chars) or "purposes." (9 chars) were
# found slipping through under a 15-char floor. Kept above ~5 so single
# tokens/short Devanagari words aren't second-guessed on length alone.
SEGMENT_MIN_CHARS = 6
SEGMENT_DEVANAGARI_MIN_RATIO = 0.3
MAX_REPLACEMENT_CHAR_RATIO = 0.01  # above this, encoding damage is unrecoverable

DEVANAGARI_RE = re.compile(r"[ऀ-ॿ]")
MULTI_SPACE_RE = re.compile(r"[ \t]+")
MULTI_BLANK_RE = re.compile(r"\n{3,}")

EMAIL_RE = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._%+\-]*[A-Za-z0-9])?@[A-Za-z0-9](?:[A-Za-z0-9.\-]*[A-Za-z0-9])?\.[A-Za-z]{2,}")
PHONE_RE = re.compile(
    r"(?<!\d)(?:\+91[\-\s]?)?0?[6-9]\d{4}[\-\s]?\d{5}(?!\d)"  # mobile, optional +91/0, optional mid-split
    r"|(?<!\d)0\d{2,4}[\-\s]\d{6,8}(?!\d)"                    # landline, STD code - number
)

# ---- boilerplate rules -----------------------------------------------
# Every rule fires on a *stripped line* unless noted otherwise.
PURE_URL_RE = re.compile(r"^https?://\S+$")

GENERIC_LINE_RULES = [("regex", PURE_URL_RE)]

PIB_TRUNCATE_RE = re.compile(r"इस विज्ञप्ति को इन भाषाओं में पढ़ें")
PIB_RELEASE_ID_RE = re.compile(r"रिलीज़\s*आईडी\s*:\s*\d+.*आगंतुक\s*पटल\s*:\s*\d+")
PIB_INITIALS_RE = re.compile(r"^[ऀ-ॿ]{2,6}(?:/[ऀ-ॿ]{2,6}){1,5}$")
PIB_EXACT_LINES = {"***", "पीडीएफ में देखने के लिए यहाँ क्लिक करें", "पीआईबी शोध", "अन्य"}

RELATED_LINK_RE = re.compile(r"^यह भी पढ़ें")

WIKI_TRUNCATE_RE = re.compile(
    r"^(सन्दर्भ|सन्दर्भ सामग्रीसभ|बाह्य कड़ियाँ|बाह्य जडीसभ|यह भी देखें|एहो सभ देखी|इन्हें भी देखें)\s*$",
    re.MULTILINE,
)
CATEGORY_LINE_RE = re.compile(r"^श्रेणी\s*:")

SOURCE_RULES = {
    "pib_hindi": {
        "truncate_at": PIB_TRUNCATE_RE,
        "line_rules": [
            ("exact", PIB_EXACT_LINES),
            ("regex", PIB_RELEASE_ID_RE),
            ("regex", PIB_INITIALS_RE),
        ],
    },
    "jagran": {"line_rules": [("regex", RELATED_LINK_RE)]},
    "bhaskar": {"line_rules": [("regex", RELATED_LINK_RE)]},
    "wikipedia": {
        "truncate_at": WIKI_TRUNCATE_RE,
        "line_rules": [("regex", CATEGORY_LINE_RE)],
    },
}

# ---- repeated per-document running headers/footers ---------------------
# Digits (and surrounding whitespace) get collapsed to a single "#" before
# counting repeats, so a page-numbered running header/footer -- identical
# except for a page number and incidental spacing -- normalizes to the
# same key and gets caught as one repeated pattern instead of N distinct
# one-off lines. See postprocess_maithili.py's version of this function
# for where it actually matters (archive_books' running header).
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
    dropped_encoding = dropped_boilerplate_short = dropped_wrong_script_short = dropped_dup = 0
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
                dropped_boilerplate_short += 1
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
        f"({dropped_encoding:,} unrecoverable encoding, {dropped_boilerplate_short:,} "
        f"too short after stripping, {dropped_dup:,} exact dupes; "
        f"{redacted_emails:,} emails / {redacted_phones:,} phones redacted), "
        f"{words_kept:,} words, {elapsed}s"
    )
    return {
        "source": name,
        "docs_in": docs_in,
        "docs_kept": docs_kept,
        "dropped_unrecoverable_encoding": dropped_encoding,
        "dropped_too_short_after_stripping": dropped_boilerplate_short,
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
        "language": "hindi",
        "stage": "postprocess (PII redaction, encoding repair, wrong-script segment filtering, boilerplate stripping, re-dedup)",
        "sources": per_source,
        "total_docs_in": total_docs_in,
        "total_docs_kept": total_docs_kept,
        "total_words": total_words,
    }
    with open(os.path.join(OUT_DIR, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    log.info("=== HINDI POSTPROCESSING DONE ===")
    for s in per_source:
        log.info(f"  {s['source']:<12} {s['docs_kept']:>10,} docs  {s['words_kept']:>13,} words")
    log.info(f"  {'TOTAL':<12} {total_docs_kept:>10,} docs  {total_words:>13,} words")
    log.info(f"Output: {OUT_DIR}")


if __name__ == "__main__":
    main()
