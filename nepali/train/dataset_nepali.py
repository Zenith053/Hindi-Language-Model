"""
Random-block sampler over the flat, memory-mapped Nepali pretraining token
stream (nepali_unigram_10000_{train,val}.bin, built by
build_pretrain_bins_nepali.py). Not a torch.utils.data.Dataset/DataLoader --
a memmap random slice is already fast enough that multi-process loading
would add nothing here, so this follows the simpler nanoGPT-style pattern
of a single get_batch() call per training step. Independent of
hindi/train/dataset_hindi.py: no shared code.
"""

import json
import os

import numpy as np
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TOKENIZED_DIR = os.path.join(SCRIPT_DIR, "..", "dataset", "tokenized")


class NepaliPretrainDataset:
    """Wraps one split's binarized token stream and samples random (x, y) blocks from it."""

    def __init__(self, manifest_path: str, block_size: int):
        with open(manifest_path, encoding="utf-8") as f:
            manifest = json.load(f)
        self.block_size = block_size
        # manifest["bin_path"] is an absolute path baked in wherever the manifest was generated
        # (e.g. this machine's /home/... path) -- stale once the manifest is copied elsewhere,
        # such as onto a Kaggle Dataset mounted at /kaggle/input/.... The .bin is always a sibling
        # of its manifest.json in this project's layout, so resolve it relative to the manifest's
        # own location instead of trusting the embedded absolute path -- portable everywhere.
        bin_filename = os.path.basename(manifest["bin_path"])
        bin_path = os.path.join(os.path.dirname(os.path.abspath(manifest_path)), bin_filename)
        # memmap: the OS pages in only the bytes actually touched, instead of loading the
        # full ~711M-token (1.4GB) stream into RAM up front
        self.data = np.memmap(bin_path, dtype=np.uint16, mode="r")
        self.stream_length = manifest["total_stream_length_with_eos"]

    def get_batch(self, batch_size: int, device: str = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
        # random contiguous windows, not document-aligned -- standard GPT pretraining practice
        # (nanoGPT does the same): the model learns "reset context" behavior from seeing eos
        # tokens inside these windows during training, so document boundaries don't need to be
        # respected by the sampler itself.
        max_start = self.stream_length - self.block_size - 1  # leaves room for the +1 shift below
        starts = torch.randint(0, max_start, (batch_size,))

        # x is block_size tokens starting at each sampled position; y is the same window shifted
        # by one token -- so y[t] is always the token that comes right after x[t], i.e. the
        # next-token-prediction target at every position simultaneously.
        x = torch.stack([torch.from_numpy(self.data[s : s + self.block_size].astype(np.int64)) for s in starts])
        y = torch.stack([torch.from_numpy(self.data[s + 1 : s + 1 + self.block_size].astype(np.int64)) for s in starts])

        if device.startswith("cuda"):
            # pin_memory + non_blocking=True overlaps the host->device copy with GPU compute,
            # instead of blocking the Python thread until the transfer finishes
            x = x.pin_memory().to(device, non_blocking=True)
            y = y.pin_memory().to(device, non_blocking=True)
        else:
            x, y = x.to(device), y.to(device)
        return x, y


def load_nepali_datasets(block_size: int, data_dir: str = None) -> tuple[NepaliPretrainDataset, NepaliPretrainDataset]:
    """Convenience constructor: returns (train_dataset, val_dataset).
    data_dir defaults to this repo's local nepali/dataset/tokenized/, but must be overridden
    (e.g. to /kaggle/input/lma-nepali-data) wherever the data lives in a separate location from
    this script, such as on Kaggle where code and data are mounted from separate Datasets."""
    data_dir = data_dir or TOKENIZED_DIR
    train_manifest = os.path.join(data_dir, "nepali_unigram_10000_train.manifest.json")
    val_manifest = os.path.join(data_dir, "nepali_unigram_10000_val.manifest.json")
    return (
        NepaliPretrainDataset(train_manifest, block_size),
        NepaliPretrainDataset(val_manifest, block_size),
    )
