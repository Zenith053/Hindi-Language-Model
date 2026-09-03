"""
Splits the already-tokenized nepali_unigram_10000.bin (built by
nepali/tokenizer/scripts/tokenize_dataset_nepali.py over ALL of dataset/final/,
train+val+test docs mixed together in source order) into three separate,
leak-free binarized streams for pretraining: train / val / test.

Uses nepali/dataset/splits/split_ids.json (from Phase 1's make_splits_nepali.py)
to label each doc. No re-tokenization happens -- this just slices the existing
token bytes via offsets.npy and writes them into per-split files, so pretraining
never sees a val/test document and evaluation never sees a train document.
Independent of hindi/train/build_pretrain_bins_hindi.py: no shared code.

Output (nepali/dataset/tokenized/):
  nepali_unigram_10000_{train,val,test}.bin
      -- uint16, docs concatenated in original order, eos_id (2) after each doc
  nepali_unigram_10000_{train,val,test}.offsets.npy
      -- int64, shape (split_docs + 1,); doc i's ids are bin[offsets[i]:offsets[i+1]]
  nepali_unigram_10000_{train,val,test}.manifest.json
      -- language, split, dtype, paths, totals

Run with the project venv (works from any cwd):
    myenv/bin/python nepali/train/build_pretrain_bins_nepali.py
"""

import json
import os

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TOKENIZED_DIR = os.path.join(SCRIPT_DIR, "..", "dataset", "tokenized")
SPLITS_DIR = os.path.join(SCRIPT_DIR, "..", "dataset", "splits")

SRC_BIN = os.path.join(TOKENIZED_DIR, "nepali_unigram_10000.bin")
SRC_OFFSETS = os.path.join(TOKENIZED_DIR, "nepali_unigram_10000.offsets.npy")
SRC_MANIFEST = os.path.join(TOKENIZED_DIR, "nepali_unigram_10000.manifest.json")
SPLIT_IDS_PATH = os.path.join(SPLITS_DIR, "split_ids.json")

DTYPE = np.uint16
EOS_ID = 2
SPLIT_NAMES = ["train", "val", "test"]  # index into this list doubles as each doc's integer label


def build_doc_labels(manifest: dict, split_ids: dict) -> np.ndarray:
    """Returns an array of length total_docs, labels[i] in {0,1,2} for train/val/test,
    using manifest['sources'] (same source order tokenize_dataset_nepali.py wrote in)
    to map each source's local line index onto its global position in the flat stream."""
    total_docs = manifest["total_docs"]
    labels = np.zeros(total_docs, dtype=np.uint8)  # default 0 (train); only val/test need overriding

    cursor = 0  # running start-offset (in doc count, not tokens) of the current source's block
    for source_stat in manifest["sources"]:
        name = source_stat["source"]
        n_docs = source_stat["docs"]
        for split_name in ("val", "test"):  # train is everything NOT explicitly listed as val/test
            local_indices = split_ids[split_name].get(name, [])
            global_indices = cursor + np.asarray(local_indices, dtype=np.int64)  # local line idx -> position in the flat doc stream
            labels[global_indices] = SPLIT_NAMES.index(split_name)
        cursor += n_docs

    assert cursor == total_docs, f"source doc counts ({cursor}) don't match manifest total_docs ({total_docs})"
    return labels


def main():
    with open(SRC_MANIFEST, encoding="utf-8") as f:
        manifest = json.load(f)
    with open(SPLIT_IDS_PATH, encoding="utf-8") as f:
        split_ids = json.load(f)

    labels = build_doc_labels(manifest, split_ids)
    counts = np.bincount(labels, minlength=3)
    print(f"doc counts -> train={counts[0]:,} val={counts[1]:,} test={counts[2]:,}")

    offsets = np.load(SRC_OFFSETS)  # int64, shape (total_docs + 1,); loaded fully, only tens of MB
    bin_mm = np.memmap(SRC_BIN, dtype=DTYPE, mode="r")  # memory-mapped, not loaded into RAM -- the source file is ~1.5GB

    out_files = {name: open(os.path.join(TOKENIZED_DIR, f"nepali_unigram_10000_{name}.bin"), "wb") for name in SPLIT_NAMES}
    out_offsets = {name: [0] for name in SPLIT_NAMES}
    out_stats = {name: {"docs": 0, "tokens_no_separators": 0} for name in SPLIT_NAMES}

    total_docs = manifest["total_docs"]
    for i in range(total_docs):
        start, end = offsets[i], offsets[i + 1]
        doc_tokens = bin_mm[start:end]  # a view into the memmap, includes the trailing eos; copied only by tobytes() below
        split_name = SPLIT_NAMES[labels[i]]

        out_files[split_name].write(doc_tokens.tobytes())
        out_offsets[split_name].append(out_offsets[split_name][-1] + len(doc_tokens))
        out_stats[split_name]["docs"] += 1
        out_stats[split_name]["tokens_no_separators"] += len(doc_tokens) - 1  # exclude the eos

        if (i + 1) % 500_000 == 0:
            print(f"  processed {i + 1:,}/{total_docs:,} docs")

    for f in out_files.values():
        f.close()

    for split_name in SPLIT_NAMES:
        offsets_arr = np.asarray(out_offsets[split_name], dtype=np.int64)
        offsets_path = os.path.join(TOKENIZED_DIR, f"nepali_unigram_10000_{split_name}.offsets.npy")
        np.save(offsets_path, offsets_arr)

        split_manifest = {
            "language": "nepali",
            "split": split_name,
            "source_manifest": os.path.abspath(SRC_MANIFEST),
            "vocab_size": manifest["vocab_size"],
            "eos_id": EOS_ID,
            "dtype": DTYPE.__name__,
            "bin_path": os.path.abspath(os.path.join(TOKENIZED_DIR, f"nepali_unigram_10000_{split_name}.bin")),
            "offsets_path": os.path.abspath(offsets_path),
            "total_docs": out_stats[split_name]["docs"],
            "total_tokens_no_separators": out_stats[split_name]["tokens_no_separators"],
            "total_stream_length_with_eos": int(offsets_arr[-1]),
        }
        manifest_path = os.path.join(TOKENIZED_DIR, f"nepali_unigram_10000_{split_name}.manifest.json")
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(split_manifest, f, indent=2, ensure_ascii=False)
        print(f"[{split_name}] docs={out_stats[split_name]['docs']:,} "
              f"tokens_no_separators={out_stats[split_name]['tokens_no_separators']:,} "
              f"stream_length_with_eos={int(offsets_arr[-1]):,}")
        print(f"  wrote {manifest_path}")


if __name__ == "__main__":
    main()
