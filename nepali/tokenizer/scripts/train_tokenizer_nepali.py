"""
Trains a SentencePiece tokenizer for Nepali on the strict-quality,
English-free corpus built by build_tokenizer_corpus_nepali.py
(nepali/train/dataset/corpus.txt, ~20M words across all 10 sources).
Independent of the Hindi side (train_tokenizer_hindi.py), no shared code,
same settings and rationale though -- see that script's docstring:
model_type=bpe, byte_fallback=True (so the tokenizer still losslessly
handles the pretraining corpus's residual code-mixed English via raw
bytes, without needing English in its own vocab), character_coverage
=0.9995 (SentencePiece's own recommendation for large-character-inventory
scripts), normalization_rule_name="identity" (corpus is already
NFC-normalized by the preprocessing pipeline; SentencePiece's default
would silently re-normalize on top of that).

Run with the project venv (works from any cwd):
    myenv/bin/python nepali/tokenizer/scripts/train_tokenizer_nepali.py --vocab-size 10000
"""

import argparse
import os

import sentencepiece as spm

from nepali_logging_setup import get_logger

log = get_logger("train_tokenizer_nepali")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CORPUS_PATH = os.path.join(SCRIPT_DIR, "..", "..", "train", "dataset", "corpus.txt")
OUT_DIR = os.path.join(SCRIPT_DIR, "..")

CHARACTER_COVERAGE = 0.9995


def main():
    ap = argparse.ArgumentParser(description=__doc__)  # argparse: reuses module docstring as CLI help text
    ap.add_argument("--vocab-size", type=int, default=10000)
    ap.add_argument("--model-type", choices=["bpe", "unigram"], default="bpe")  # argparse: restricts valid values
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)  # exist_ok=True: no error if dir already exists
    model_prefix = os.path.join(OUT_DIR, f"nepali_{args.model_type}_{args.vocab_size}")

    log.info(f"training: corpus={CORPUS_PATH} vocab_size={args.vocab_size} "
              f"model_type={args.model_type} -> {model_prefix}.model")

    spm.SentencePieceTrainer.train(  # sentencepiece: trains and writes .model/.vocab to model_prefix
        input=CORPUS_PATH,
        model_prefix=model_prefix,
        vocab_size=args.vocab_size,
        model_type=args.model_type,
        character_coverage=CHARACTER_COVERAGE,
        byte_fallback=True,  # unseen chars fall back to raw UTF-8 bytes instead of <unk>
        normalization_rule_name="identity",  # skip SentencePiece's own normalization (corpus is pre-NFC-normalized)
        unk_id=0,
        bos_id=1,
        eos_id=2,
        pad_id=3,
    )

    log.info(f"DONE: wrote {model_prefix}.model and {model_prefix}.vocab")

    sp = spm.SentencePieceProcessor(model_file=f"{model_prefix}.model")  # sentencepiece: reload to sanity-check
    log.info(f"loaded back OK, vocab_size={sp.get_piece_size()}")
    for sample in ["नेपाल सरकारले आज नयाँ योजना घोषणा गर्यो।", "प्रधानमन्त्रीले भने"]:
        pieces = sp.encode(sample, out_type=str)  # sentencepiece: encode to human-readable piece strings
        log.info(f"  sample: {sample!r} -> {pieces}")


if __name__ == "__main__":
    main()
