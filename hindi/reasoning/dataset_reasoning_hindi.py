"""
Batch sampler for the Hindi reasoning-finetuning data prepared by
prepare_reasoning_hindi.py. Same design as the earlier
dataset_sft_hindi.py: examples are independent and variable-length, so
batches use dynamic right-padding -- safe with zero extra masking machinery
because the model is a pure causal decoder (the causal mask already stops
every real token from attending to anything after it, so trailing pad
tokens never influence any real position's output). Independent of
nepali/reasoning/dataset_reasoning_nepali.py -- no shared code.
"""

import os

import numpy as np
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TOKENIZED_DIR = os.path.join(SCRIPT_DIR, "dataset", "tokenized")

PAD_ID = 3  # hindi_unigram_10000.model's <pad> piece (id 3, alongside <unk>=0 <s>=1 </s>=2)
IGNORE_INDEX = -100  # F.cross_entropy's default ignore_index -- see transformer_hindi.py's forward()


class HindiReasoningDataset:
    """Loads one split's (examples, offsets, prompt_lens) fully into RAM -- only tens of
    thousands of tokens total here -- and samples random examples (with replacement) per
    batch, building loss-masked (x, y) pairs."""

    def __init__(self, bin_path: str, offsets_path: str, prompt_lens_path: str):
        self.data = np.fromfile(bin_path, dtype=np.uint16)
        self.offsets = np.load(offsets_path)  # int64 (n+1,): example i is data[offsets[i]:offsets[i+1]]
        self.prompt_lens = np.load(prompt_lens_path)  # int64 (n,): tokens to mask from the loss at the start of each example
        self.n_examples = len(self.prompt_lens)

    def get_batch(self, batch_size: int, device: str = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
        idxs = np.random.randint(0, self.n_examples, size=batch_size)  # with replacement -- over many steps this approximates multiple epochs
        examples = []
        for i in idxs:
            ids = self.data[self.offsets[i]: self.offsets[i + 1]].astype(np.int64)
            examples.append((ids, int(self.prompt_lens[i])))

        max_len = max(len(ids) for ids, _ in examples) - 1  # -1: each length-L example yields L-1 (x, y) pairs (next-token shift)
        x = torch.full((batch_size, max_len), PAD_ID, dtype=torch.long)
        y = torch.full((batch_size, max_len), IGNORE_INDEX, dtype=torch.long)

        for row, (ids, prompt_len) in enumerate(examples):
            L = len(ids)
            x_row = ids[: L - 1]
            y_row = ids[1:L].copy()
            # mask every target position that predicts a *prompt* token -- position i (predicting
            # ids[i+1]) is kept only once ids[i+1] is part of the answer, i.e. i+1 >= prompt_len
            keep_from = max(0, prompt_len - 1)
            y_row[:keep_from] = IGNORE_INDEX
            x[row, : L - 1] = torch.from_numpy(x_row)
            y[row, : L - 1] = torch.from_numpy(y_row)
            # positions [L-1, max_len) stay PAD_ID / IGNORE_INDEX from the torch.full() init above

        if device.startswith("cuda"):
            # pin_memory + non_blocking=True overlaps the host->device copy with GPU compute,
            # instead of blocking the Python thread until the transfer finishes
            x = x.pin_memory().to(device, non_blocking=True)
            y = y.pin_memory().to(device, non_blocking=True)
        else:
            x, y = x.to(device), y.to(device)
        return x, y


def load_hindi_reasoning_datasets(data_dir: str = None) -> tuple[HindiReasoningDataset, HindiReasoningDataset]:
    """Convenience constructor: returns (train_dataset, val_dataset)."""
    data_dir = data_dir or TOKENIZED_DIR
    def _split(name):
        return HindiReasoningDataset(
            os.path.join(data_dir, f"hindi_reasoning_{name}.bin"),
            os.path.join(data_dir, f"hindi_reasoning_{name}.offsets.npy"),
            os.path.join(data_dir, f"hindi_reasoning_{name}.prompt_lens.npy"),
        )
    return _split("train"), _split("val")
