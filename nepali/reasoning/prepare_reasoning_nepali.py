"""
Tokenizes the synthetic reasoning dataset (generate_reasoning_nepali.py's
train.jsonl/val.jsonl) with the *same* Nepali tokenizer used for pretraining
(nepali_unigram_10000.model), and writes a masked-loss binary dataset in the
same format as the Hindi side: each example is prompt+answer_cue+answer+eos,
with a recorded prompt length so training only scores the answer tokens.
Independent of hindi/reasoning/prepare_reasoning_hindi.py.

Only train/val get tokenized -- test splits are evaluated directly from
their raw JSONL text via evaluate_reasoning_nepali.py.

Output (nepali/reasoning/dataset/tokenized/):
  nepali_reasoning_{train,val}.bin/.offsets.npy/.prompt_lens.npy
  nepali_reasoning.manifest.json

Run (from repo root, with the project venv):
    myenv/bin/python nepali/reasoning/prepare_reasoning_nepali.py
"""

import json
import logging
import os

import numpy as np
import sentencepiece as spm

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(SCRIPT_DIR, "dataset")
OUT_DIR = os.path.join(SCRIPT_DIR, "dataset", "tokenized")
DEFAULT_MODEL = os.path.join(SCRIPT_DIR, "..", "tokenizer", "nepali_unigram_10000.model")

BLOCK_SIZE = 256
EOS_ID = 2
ANSWER_CUE = "\nजवाफ: "  # Nepali for "Answer:" -- must exactly match evaluate_reasoning_nepali.py's ANSWER_CUE

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] prepare_reasoning_nepali: %(message)s",
                     datefmt="%Y-%m-%d %H:%M:%S")
log = logging.getLogger("prepare_reasoning_nepali")


def process_split(path: str, sp: spm.SentencePieceProcessor, split_name: str, out_dir: str):
    ids_concat = []
    offsets = [0]
    prompt_lens = []
    kept = dropped_too_long = 0

    with open(path, encoding="utf-8") as f:
        for line in f:
            ex = json.loads(line)
            prompt_text = ex["prompt"] + ANSWER_CUE
            full_text = prompt_text + ex["answer"]

            prompt_ids = sp.encode(prompt_text, out_type=int)
            full_ids = sp.encode(full_text, out_type=int) + [EOS_ID]

            if len(full_ids) > BLOCK_SIZE:
                dropped_too_long += 1
                continue

            prompt_len = min(len(prompt_ids), len(full_ids) - 1)
            ids_concat.extend(full_ids)
            offsets.append(offsets[-1] + len(full_ids))
            prompt_lens.append(prompt_len)
            kept += 1

    log.info(f"  {split_name}: kept={kept:,} dropped_too_long={dropped_too_long:,}")

    ids_arr = np.asarray(ids_concat, dtype=np.uint16)
    offsets_arr = np.asarray(offsets, dtype=np.int64)
    prompt_lens_arr = np.asarray(prompt_lens, dtype=np.int64)

    ids_arr.tofile(os.path.join(out_dir, f"nepali_reasoning_{split_name}.bin"))
    np.save(os.path.join(out_dir, f"nepali_reasoning_{split_name}.offsets.npy"), offsets_arr)
    np.save(os.path.join(out_dir, f"nepali_reasoning_{split_name}.prompt_lens.npy"), prompt_lens_arr)

    return {"split": split_name, "kept": kept, "dropped_too_long": dropped_too_long, "total_tokens": int(offsets_arr[-1])}


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    sp = spm.SentencePieceProcessor(model_file=DEFAULT_MODEL)
    log.info(f"loaded tokenizer {DEFAULT_MODEL}, vocab_size={sp.get_piece_size()}")

    stats = [
        process_split(os.path.join(DATASET_DIR, "train.jsonl"), sp, "train", OUT_DIR),
        process_split(os.path.join(DATASET_DIR, "val.jsonl"), sp, "val", OUT_DIR),
    ]

    manifest = {
        "language": "nepali", "tokenizer_model": os.path.abspath(DEFAULT_MODEL),
        "block_size": BLOCK_SIZE, "eos_id": EOS_ID, "answer_cue": ANSWER_CUE,
        "loss_masking": "prompt+answer_cue tokens excluded from loss; only the answer tokens onward are trained on",
        "splits": stats,
    }
    manifest_path = os.path.join(OUT_DIR, "nepali_reasoning.manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    log.info(f"wrote {manifest_path}")


if __name__ == "__main__":
    main()
