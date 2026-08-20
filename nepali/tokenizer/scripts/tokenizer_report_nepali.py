"""
Reports the three Phase-1 tokenizer deliverables eval_tokenizer_nepali.py
doesn't cover for the final Nepali tokenizer (nepali_unigram_10000.model):
per-piece token-frequency statistics, worked tokenization examples, and
unknown-token statistics (true <unk> plus byte-fallback emissions).
Independent of the Hindi side (tokenizer_report_hindi.py), no shared code.

Run with the project venv (works from any cwd):
    myenv/bin/python nepali/tokenizer/scripts/tokenizer_report_nepali.py
"""

import argparse
import json
import os
import random
import re
from collections import Counter  # Counter: dict subclass for tallying token-id frequencies

import sentencepiece as spm

from nepali_logging_setup import get_logger

log = get_logger("tokenizer_report_nepali")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(SCRIPT_DIR, "..", "..", "dataset", "final")
DEFAULT_MODEL = os.path.join(SCRIPT_DIR, "..", "nepali_unigram_10000.model")

SOURCE_NAMES = [
    "wikipedia", "wikibooks", "onlinekhabar", "nepalnews", "nepalpatra", "deshsanchar",
    "sangraha", "indiccorp", "nepali_text_corpus", "iitb",
    "gorkhapatraonline", "kantipur_epaper",
]
SAMPLE_DOCS_PER_SOURCE = 2000
TOP_N = 30
EXAMPLE_SOURCES = ["wikipedia", "onlinekhabar", "gorkhapatraonline"]

TEXT_RE = re.compile(r'"text":\s*"(.*)"\}\s*$')  # regex: fallback extraction of "text" field from malformed JSON


def sample_docs(path, n, seed=0):
    """Reservoir-sample n docs. Falls back to a regex text-field extraction
    for malformed JSON lines (kantipur_epaper.jsonl has a stray token
    spliced into some records) rather than dropping the source entirely."""
    rng = random.Random(seed)  # seeded RNG for reproducible sampling
    reservoir = []
    with open(path, encoding="utf-8") as f:  # context manager: auto-closes the file
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:  # try/except: fall back to regex when a line fails strict JSON parsing
                text = json.loads(line)["text"]
            except json.JSONDecodeError:
                m = TEXT_RE.search(line)
                if not m:
                    continue
                text = m.group(1)
            if len(reservoir) < n:
                reservoir.append(text)
            else:
                j = rng.randint(0, i)  # reservoir sampling: replace with decaying probability
                if j < n:
                    reservoir[j] = text
    return reservoir


def pick_example_sentence(text, min_chars=40, max_chars=200):
    """Pull one readable sentence-length chunk out of a doc for a worked
    tokenization example, rather than showing a whole (long) document."""
    parts = re.split(r"(?<=[।.!?])\s+", text.strip())  # regex: lookbehind split after sentence-ending punctuation
    for p in parts:
        if min_chars <= len(p) <= max_chars:
            return p
    return text[:max_chars].strip()


def main():
    ap = argparse.ArgumentParser(description=__doc__)  # argparse: reuses module docstring as CLI help text
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--sample-docs", type=int, default=SAMPLE_DOCS_PER_SOURCE)
    args = ap.parse_args()

    sp = spm.SentencePieceProcessor(model_file=args.model)  # sentencepiece: loads trained tokenizer model
    vocab_size = sp.get_piece_size()
    unk_id = sp.unk_id()  # sentencepiece: reserved id for the <unk> piece
    log.info(f"loaded {args.model}, vocab_size={vocab_size}, unk_id={unk_id}")

    piece_counts = Counter()  # collections.Counter: tallies how often each token id appears
    total_tokens = 0
    unk_count = 0
    byte_fallback_count = 0
    texts_by_source = {}

    for name in SOURCE_NAMES:
        path = os.path.join(DATASET_DIR, f"{name}.jsonl")
        texts = sample_docs(path, args.sample_docs)
        texts_by_source[name] = texts
        for text in texts:
            ids = sp.encode(text, out_type=int)  # sentencepiece: encode text to token ids
            total_tokens += len(ids)
            for tid in ids:
                piece_counts[tid] += 1
                if tid == unk_id:
                    unk_count += 1
                piece = sp.id_to_piece(tid)  # sentencepiece: token id -> surface string
                if piece.startswith("<0x") and piece.endswith(">"):  # byte-fallback pieces look like "<0xXX>"
                    byte_fallback_count += 1
        log.info(f"  {name:<20} sampled {len(texts)} docs")

    most_common = piece_counts.most_common(TOP_N)  # Counter method: top-N (id, count) pairs by frequency
    top_n_coverage = sum(c for _, c in most_common) / max(total_tokens, 1)  # generator expr, unpacks tuple
    used_pieces = len(piece_counts)
    unused_pieces = vocab_size - used_pieces

    log.info("=== TOKEN FREQUENCY ===")
    log.info(f"  distinct pieces seen: {used_pieces}/{vocab_size} ({used_pieces / vocab_size:.1%}); "
             f"{unused_pieces} vocab pieces never appeared in the sample")
    log.info(f"  top-{TOP_N} pieces cover {top_n_coverage:.1%} of all sampled tokens")
    for tid, count in most_common[:15]:
        piece = sp.id_to_piece(tid)
        log.info(f"    {piece!r:<15} id={tid:<6} count={count:>8,}  ({count / total_tokens:.3%})")

    log.info("=== UNKNOWN-TOKEN STATS ===")
    log.info(f"  true <unk> emissions: {unk_count}/{total_tokens} ({unk_count / max(total_tokens, 1):.4%})")
    log.info(f"  byte-fallback emissions (char had no native vocab piece): "
             f"{byte_fallback_count}/{total_tokens} ({byte_fallback_count / max(total_tokens, 1):.4%})")

    log.info("=== TOKENIZATION EXAMPLES ===")
    examples = []
    for name in EXAMPLE_SOURCES:
        texts = texts_by_source.get(name, [])
        if not texts:
            continue
        sent = pick_example_sentence(texts[0])
        pieces = sp.encode(sent, out_type=str)  # sentencepiece: encode to human-readable piece strings
        words = len(sent.split())
        log.info(f"  [{name}] {sent}")
        log.info(f"    -> {pieces}")
        log.info(f"    words={words} tokens={len(pieces)} fertility={len(pieces) / max(words, 1):.3f}")
        examples.append({"source": name, "text": sent, "pieces": pieces,
                          "words": words, "tokens": len(pieces)})

    out = {
        "model": args.model,
        "vocab_size": vocab_size,
        "unk_id": unk_id,
        "sample_docs_per_source": args.sample_docs,
        "total_tokens_sampled": total_tokens,
        "token_frequency": {
            "distinct_pieces_used": used_pieces,
            "unused_vocab_pieces": unused_pieces,
            f"top_{TOP_N}_coverage": round(top_n_coverage, 4),
            "top_pieces": [{"piece": sp.id_to_piece(tid), "id": tid, "count": count,  # list comprehension
                             "share": round(count / total_tokens, 6)} for tid, count in most_common],
        },
        "unknown_token_stats": {
            "true_unk_count": unk_count,
            "true_unk_rate": round(unk_count / max(total_tokens, 1), 6),
            "byte_fallback_count": byte_fallback_count,
            "byte_fallback_rate": round(byte_fallback_count / max(total_tokens, 1), 6),
        },
        "tokenization_examples": examples,
    }

    # os.path tricks: swap model dir/basename to derive the sibling *_freq_report.json path
    out_path = os.path.join(os.path.dirname(args.model),
                             os.path.basename(args.model).replace(".model", "_freq_report.json"))
    with open(out_path, "w", encoding="utf-8") as f:  # context manager: auto-closes the file
        json.dump(out, f, indent=2, ensure_ascii=False)  # ensure_ascii=False keeps Unicode readable in file
    log.info(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
