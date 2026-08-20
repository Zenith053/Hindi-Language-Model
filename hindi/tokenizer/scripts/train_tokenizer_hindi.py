"""
Trains a SentencePiece tokenizer for Hindi on the curated, English-free
corpus built by build_tokenizer_corpus_hindi.py
(hindi/train/dataset/corpus.txt, ~2M words from pib_hindi). Independent of
the Nepali side (train_tokenizer_nepali.py), no shared code.

Key settings and why:
  - model_type="bpe": byte-pair-encoding merges, the common choice for
    from-scratch LM tokenizers (GPT/LLaMA-style). Unigram is SentencePiece's
    other option -- switch via --model-type if unigram is what's wanted
    instead, nothing else here depends on the choice.
  - byte_fallback=True: per the earlier tokenizer-strategy decision -- this
    corpus is deliberately English-free so vocab isn't spent on English
    subwords, but the actual pretraining corpus (hindi/dataset/final/)
    keeps its natural ~2% code-mixed English as-is. byte_fallback means
    the tokenizer falls back to raw bytes for anything outside its
    Devanagari-trained vocab (English words, emoji, stray symbols) instead
    of mapping them to a single <unk> and losing that content.
  - character_coverage=0.9995: SentencePiece's own recommended value for
    languages with large character inventories (Devanagari's many
    conjuncts/matras), vs. 1.0 which is only advised for small alphabets.
  - normalization_rule_name="identity": the corpus is already NFC-
    normalized by the preprocessing pipeline (see preprocess_hindi.py);
    SentencePiece's default "nmt_nfkc" would re-normalize (NFKC, plus
    whitespace/punctuation rewrites) on top of that, which risks silently
    altering already-cleaned text. Identity leaves it untouched.
  - unk/bos/eos/pad ids fixed at 0/1/2/3: standard special-token layout
    for LM training frameworks that expect a pad token to exist.

Run with the project venv (works from any cwd):
    myenv/bin/python hindi/tokenizer/scripts/train_tokenizer_hindi.py --vocab-size 10000
"""

import argparse
import os

import sentencepiece as spm

from hindi_logging_setup import get_logger

log = get_logger("train_tokenizer_hindi")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CORPUS_PATH = os.path.join(SCRIPT_DIR, "..", "..", "train", "dataset", "corpus.txt")
OUT_DIR = os.path.join(SCRIPT_DIR, "..")

CHARACTER_COVERAGE = 0.9995


def main():
    ap = argparse.ArgumentParser(description=__doc__)  # argparse setup; reuses module docstring as --help text
    ap.add_argument("--vocab-size", type=int, default=10000)
    ap.add_argument("--model-type", choices=["bpe", "unigram"], default="bpe")  # choices= restricts valid CLI values
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)  # exist_ok=True: no error if dir already exists
    model_prefix = os.path.join(OUT_DIR, f"hindi_{args.model_type}_{args.vocab_size}")

    log.info(f"training: corpus={CORPUS_PATH} vocab_size={args.vocab_size} "
              f"model_type={args.model_type} -> {model_prefix}.model")

    spm.SentencePieceTrainer.train(  # kwargs-only call: trains and writes {model_prefix}.model/.vocab to disk
        input=CORPUS_PATH,
        model_prefix=model_prefix,
        vocab_size=args.vocab_size,
        model_type=args.model_type,
        character_coverage=CHARACTER_COVERAGE,
        byte_fallback=True,  # falls back to raw bytes for chars outside the trained vocab, instead of <unk>
        normalization_rule_name="identity",  # skip SentencePiece's default NFKC re-normalization
        unk_id=0,
        bos_id=1,
        eos_id=2,
        pad_id=3,
    )

    log.info(f"DONE: wrote {model_prefix}.model and {model_prefix}.vocab")

    sp = spm.SentencePieceProcessor(model_file=f"{model_prefix}.model")  # reload trained model to sanity-check it
    log.info(f"loaded back OK, vocab_size={sp.get_piece_size()}")
    for sample in ["भारत सरकार ने आज एक नई योजना की घोषणा की।", "प्रधानमंत्री नरेन्द्र मोदी ने कहा"]:
        pieces = sp.encode(sample, out_type=str)  # out_type=str -> human-readable subword strings, not ids
        log.info(f"  sample: {sample!r} -> {pieces}")


if __name__ == "__main__":
    main()
