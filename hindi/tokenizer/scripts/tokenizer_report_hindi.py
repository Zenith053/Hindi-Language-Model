"""
Reports the three Phase-1 tokenizer deliverables eval_tokenizer_hindi.py
doesn't cover for the final Hindi tokenizer (hindi_unigram_10000.model):
per-piece token-frequency statistics, worked tokenization examples, and
unknown-token statistics (true <unk> plus byte-fallback emissions).
Independent of the Nepali side (tokenizer_report_nepali.py), no shared code.

Run with the project venv (works from any cwd):
    myenv/bin/python hindi/tokenizer/scripts/tokenizer_report_hindi.py
"""

import argparse
import json
import os
import random
import re
from collections import Counter

import sentencepiece as spm

from hindi_logging_setup import get_logger

log = get_logger("tokenizer_report_hindi")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(SCRIPT_DIR, "..", "..", "dataset", "final")
DEFAULT_MODEL = os.path.join(SCRIPT_DIR, "..", "hindi_unigram_10000.model")

SOURCE_NAMES = ["wikipedia", "wikisource", "pib_hindi", "jagran", "bhaskar", "gigalekh", "indiccorp", "iitb"]
SAMPLE_DOCS_PER_SOURCE = 2000
TOP_N = 30
EXAMPLE_SOURCES = ["wikipedia", "pib_hindi", "jagran"]


def sample_docs(path, n, seed=0):
    rng = random.Random(seed)  # seeded RNG instance for reproducible sampling
    reservoir = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            rec = json.loads(line)  # each JSONL line is one JSON record
            text = rec["text"]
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
    parts = re.split(r"(?<=[।.!?])\s+", text.strip())  # lookbehind split: keeps sentence-ending punctuation attached
    for p in parts:
        if min_chars <= len(p) <= max_chars:
            return p
    return text[:max_chars].strip()


def main():
    ap = argparse.ArgumentParser(description=__doc__)  # argparse setup; reuses module docstring as --help text
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--sample-docs", type=int, default=SAMPLE_DOCS_PER_SOURCE)
    args = ap.parse_args()

    sp = spm.SentencePieceProcessor(model_file=args.model)  # load trained SentencePiece model
    vocab_size = sp.get_piece_size()
    unk_id = sp.unk_id()  # id reserved for out-of-vocab tokens (0, per training config)
    log.info(f"loaded {args.model}, vocab_size={vocab_size}, unk_id={unk_id}")

    piece_counts = Counter()  # maps token id -> frequency across all sampled docs
    total_tokens = 0
    unk_count = 0
    byte_fallback_count = 0
    texts_by_source = {}

    for name in SOURCE_NAMES:
        path = os.path.join(DATASET_DIR, f"{name}.jsonl")
        texts = sample_docs(path, args.sample_docs)
        texts_by_source[name] = texts
        for text in texts:
            ids = sp.encode(text, out_type=int)  # SentencePiece encode, out_type=int -> token ids
            total_tokens += len(ids)
            for tid in ids:
                piece_counts[tid] += 1  # Counter auto-initializes missing keys to 0
                if tid == unk_id:
                    unk_count += 1
                piece = sp.id_to_piece(tid)  # id -> string form, e.g. "<0xE0>" for a byte-fallback piece
                if piece.startswith("<0x") and piece.endswith(">"):  # byte-fallback pieces are hex-escaped like this
                    byte_fallback_count += 1
        log.info(f"  {name:<12} sampled {len(texts)} docs")

    most_common = piece_counts.most_common(TOP_N)  # Counter.most_common: top-N (id, count) pairs by frequency
    top_n_coverage = sum(c for _, c in most_common) / max(total_tokens, 1)  # generator expr sums counts, ignoring ids
    used_pieces = len(piece_counts)
    unused_pieces = vocab_size - used_pieces

    log.info("=== TOKEN FREQUENCY ===")
    log.info(f"  distinct pieces seen: {used_pieces}/{vocab_size} ({used_pieces / vocab_size:.1%}); "
             f"{unused_pieces} vocab pieces never appeared in the sample")
    log.info(f"  top-{TOP_N} pieces cover {top_n_coverage:.1%} of all sampled tokens")
    for tid, count in most_common[:15]:
        piece = sp.id_to_piece(tid)
        log.info(f"    {piece!r:<15} id={tid:<6} count={count:>8,}  ({count / total_tokens:.3%})")  # !r uses repr() for quoting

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
        pieces = sp.encode(sent, out_type=str)  # out_type=str -> human-readable subword strings, not ids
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
            f"top_{TOP_N}_coverage": round(top_n_coverage, 4),  # f-string used as a dict key
            "top_pieces": [{"piece": sp.id_to_piece(tid), "id": tid, "count": count,  # list-of-dicts comprehension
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

    # os.path.dirname/basename chaining: derive sibling output path from the model path
    out_path = os.path.join(os.path.dirname(args.model),
                             os.path.basename(args.model).replace(".model", "_freq_report.json"))
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)  # ensure_ascii=False keeps Devanagari readable
    log.info(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
