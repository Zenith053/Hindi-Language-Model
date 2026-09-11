"""
Batch sampler for the Nepali reasoning-finetuning data prepared by
prepare_reasoning_nepali.py. Same design as the Hindi side: examples are
independent and variable-length, so batches use dynamic right-padding --
safe with zero extra masking machinery because the model is a pure causal
decoder (the causal mask already stops every real token from attending to
anything after it, so trailing pad tokens never influence any real
position's output). Independent of hindi/reasoning/dataset_reasoning_hindi.py.
"""

import os

import numpy as np
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TOKENIZED_DIR = os.path.join(SCRIPT_DIR, "dataset", "tokenized")

PAD_ID = 3  # nepali_unigram_10000.model's <pad> piece (id 3, alongside <unk>=0 <s>=1 </s>=2)
IGNORE_INDEX = -100  # F.cross_entropy's default ignore_index -- see transformer_nepali.py's forward()


class NepaliReasoningDataset:
    """Loads one split's (examples, offsets, prompt_lens) fully into RAM and samples random
    examples (with replacement) per batch, building loss-masked (x, y) pairs."""

    def __init__(self, bin_path: str, offsets_path: str, prompt_lens_path: str):
        self.data = np.fromfile(bin_path, dtype=np.uint16)
        self.offsets = np.load(offsets_path)
        self.prompt_lens = np.load(prompt_lens_path)
        self.n_examples = len(self.prompt_lens)

    def get_batch(self, batch_size: int, device: str = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
        idxs = np.random.randint(0, self.n_examples, size=batch_size)
        examples = []
        for i in idxs:
            ids = self.data[self.offsets[i]: self.offsets[i + 1]].astype(np.int64)
            examples.append((ids, int(self.prompt_lens[i])))

        max_len = max(len(ids) for ids, _ in examples) - 1
        x = torch.full((batch_size, max_len), PAD_ID, dtype=torch.long)
        y = torch.full((batch_size, max_len), IGNORE_INDEX, dtype=torch.long)

        for row, (ids, prompt_len) in enumerate(examples):
            L = len(ids)
            x_row = ids[: L - 1]
            y_row = ids[1:L].copy()
            keep_from = max(0, prompt_len - 1)
            y_row[:keep_from] = IGNORE_INDEX
            x[row, : L - 1] = torch.from_numpy(x_row)
            y[row, : L - 1] = torch.from_numpy(y_row)

        if device.startswith("cuda"):
            x = x.pin_memory().to(device, non_blocking=True)
            y = y.pin_memory().to(device, non_blocking=True)
        else:
            x, y = x.to(device), y.to(device)
        return x, y


def load_nepali_reasoning_datasets(data_dir: str = None) -> tuple[NepaliReasoningDataset, NepaliReasoningDataset]:
    """Convenience constructor: returns (train_dataset, val_dataset)."""
    data_dir = data_dir or TOKENIZED_DIR
    def _split(name):
        return NepaliReasoningDataset(
            os.path.join(data_dir, f"nepali_reasoning_{name}.bin"),
            os.path.join(data_dir, f"nepali_reasoning_{name}.offsets.npy"),
            os.path.join(data_dir, f"nepali_reasoning_{name}.prompt_lens.npy"),
        )
    return _split("train"), _split("val")
