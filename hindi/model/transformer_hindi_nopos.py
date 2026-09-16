"""
BONUS ABLATION: Hindi Model H with positional embeddings removed entirely.

Everything below the input-representation stage is byte-for-byte IDENTICAL to
hindi/model/transformer_hindi.py -- CausalSelfAttention, FeedForward, and
TransformerBlock are imported unchanged from there, since none of them touch
positional information (self-attention itself has no built-in notion of
sequence order; that's exactly why positional embeddings exist in the first
place). The only change is InputEmbedding: no nn.Embedding position table, no
positional vector added to the token embedding before the first block.

Without any positional signal, every token's representation is a function of
its identity alone -- two identical tokens at different positions in the
sequence get IDENTICAL representations going into attention, and the causal
mask is the only thing that still breaks permutation symmetry (it tells the
model *how many* preceding tokens exist, but not *which* positions they were
at, nor their relative order among each other for tokens both k). Concretely
this should break: word-order-dependent syntax, copying/induction behavior
that relies on relative offsets, and any task needing to know "this token is
N positions before that one." See report/Bonus_Ablation_Report.md for the
measured effect on perplexity, generation quality, and attention patterns.
"""

import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
from transformer_hindi import (  # noqa: E402 -- import after sys.path setup
    CausalSelfAttention,
    FeedForward,
    HindiTransformerConfig,
    TransformerBlock,
)

# re-exported so callers (train/eval scripts) can `from transformer_hindi_nopos import
# HindiTransformerConfig` without also reaching into transformer_hindi.py directly
__all__ = ["HindiTransformerConfig", "NoPosInputEmbedding", "HindiTransformerNoPos"]


class NoPosInputEmbedding(nn.Module):
    """Token embeddings only -- no positional signal injected, and no position table
    to inject one from. This is the entire ablation: everything else in the model
    is unmodified."""

    def __init__(self, config: HindiTransformerConfig):
        super().__init__()
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        # token_ids: (B, T) -> (B, T, d_model); no position lookup, no addition
        return self.dropout(self.token_embedding(token_ids))


class HindiTransformerNoPos(nn.Module):
    """Decoder-only LM identical to HindiTransformer except for input representation:
    input embedding (token-only) -> N transformer blocks -> final norm -> output head."""

    def __init__(self, config: HindiTransformerConfig):
        super().__init__()
        self.config = config
        self.input_embedding = NoPosInputEmbedding(config)
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layer)])
        self.ln_f = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=True)

        if config.tie_embeddings:
            self.lm_head.weight = self.input_embedding.token_embedding.weight

        self.apply(self._init_weights)

        # same GPT-2-style residual-projection rescaling as HindiTransformer -- see that
        # file's comment; unrelated to the ablation, needed for stable training regardless
        for name, param in self.named_parameters():
            if name.endswith("out_proj.weight") or name.endswith("fc2.weight"):
                nn.init.normal_(param, mean=0.0, std=0.02 / (2 * config.n_layer) ** 0.5)

    def _init_weights(self, module: nn.Module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, token_ids: torch.Tensor, targets: torch.Tensor = None):
        x = self.input_embedding(token_ids)  # (B, T, d_model) -- token identity only
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, self.config.vocab_size), targets.view(-1), ignore_index=-100)
        return logits, loss

    def get_num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
