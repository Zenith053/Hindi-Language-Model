"""
Decoder-only (GPT-style) Transformer for the Nepali monolingual LM (Model L).
Built from primitive PyTorch layers only (nn.Linear, nn.Embedding, nn.LayerNorm,
nn.Dropout) -- no nn.Transformer*, no HuggingFace model classes. Independent of
hindi/model/transformer_hindi.py: no shared code, no shared weights.

Same architecture shape as Model H (d_model=384, n_layer=12, n_head=6, d_ff=1536,
~25.2M params) but with fixed sinusoidal positional encodings instead of a
learned positional embedding table -- see InputEmbedding below.
"""

import json
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class NepaliTransformerConfig:  # dataclass: auto-generates __init__/__repr__ from the type-annotated fields below
    vocab_size: int
    block_size: int  # max sequence length the precomputed sinusoidal table covers
    d_model: int
    n_layer: int
    n_head: int
    d_ff: int
    dropout: float
    tie_embeddings: bool = True

    @classmethod
    def from_json(cls, path: str) -> "NepaliTransformerConfig":  # forward-referenced return type in quotes since the class isn't fully defined yet at this point
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}  # drop non-architecture keys (tokenizer_model, eos_id, ...)
        return cls(**known)  # ** unpacks the dict into keyword arguments


class SinusoidalPositionalEncoding(nn.Module):
    """Fixed (non-learned) absolute positional encoding, precomputed once at construction time."""

    def __init__(self, config: NepaliTransformerConfig):
        super().__init__()
        assert config.d_model % 2 == 0, "d_model must be even to pair sin/cos channels"
        position = torch.arange(config.block_size).unsqueeze(1).float()  # (block_size, 1) -- absolute position index per row
        # geometric progression of frequencies: 1/10000^(2i/d_model) for i in 0..d_model/2-1, computed in log-space for numerical stability
        div_term = torch.exp(torch.arange(0, config.d_model, 2).float() * (-math.log(10000.0) / config.d_model))
        pe = torch.zeros(config.block_size, config.d_model)
        pe[:, 0::2] = torch.sin(position * div_term)  # even channels -> sin; position*div_term broadcasts to (block_size, d_model/2)
        pe[:, 1::2] = torch.cos(position * div_term)  # odd channels -> cos
        self.register_buffer("pe", pe, persistent=False)  # buffer, not a Parameter: fixed table, never updated by the optimizer, and not saved in checkpoints since it's cheaply recomputed

    def forward(self, T: int) -> torch.Tensor:
        return self.pe[:T]  # (T, d_model) -- slice to the current sequence length


class InputEmbedding(nn.Module):
    """Token embedding + fixed sinusoidal positional encoding, combined and dropped out."""

    def __init__(self, config: NepaliTransformerConfig):
        super().__init__()  # required first call so nn.Module's internal parameter/module registry is set up
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)  # lookup table, shape (vocab_size, d_model)
        self.positional_encoding = SinusoidalPositionalEncoding(config)  # no learned parameters, unlike Model H's learned positional embedding
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        # token_ids: (B, T) integer ids, T <= block_size (enforced by caller)
        B, T = token_ids.shape
        tok_emb = self.token_embedding(token_ids)  # (B, T, d_model)
        pos_emb = self.positional_encoding(T)  # (T, d_model)
        x = tok_emb + pos_emb  # broadcasts (T, d_model) over the batch dim -> (B, T, d_model)
        return self.dropout(x)


class CausalSelfAttention(nn.Module):
    """Multi-head scaled dot-product attention with a causal mask, from first principles."""

    def __init__(self, config: NepaliTransformerConfig):
        super().__init__()
        assert config.d_model % config.n_head == 0, "d_model must divide evenly across heads"
        self.n_head = config.n_head
        self.d_k = config.d_model // config.n_head  # per-head subspace dimension

        self.qkv_proj = nn.Linear(config.d_model, 3 * config.d_model)  # one matmul produces Q, K, V stacked together
        self.out_proj = nn.Linear(config.d_model, config.d_model)  # W_O: recombines concatenated heads back to d_model

        self.attn_dropout = nn.Dropout(config.dropout)  # dropout on attention probabilities (post-softmax)
        self.resid_dropout = nn.Dropout(config.dropout)  # dropout on this sublayer's output, before the residual add happens in the block

        # lower-triangular ones mask, precomputed once up to block_size; register_buffer so it moves with .to(device)/.cuda() but isn't a trainable parameter
        causal_mask = torch.tril(torch.ones(config.block_size, config.block_size, dtype=torch.bool))
        self.register_buffer("causal_mask", causal_mask, persistent=False)  # persistent=False: excluded from state_dict, it's derived not learned

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, d_model)
        B, T, d_model = x.shape

        qkv = self.qkv_proj(x)  # (B, T, 3*d_model)
        q, k, v = qkv.split(d_model, dim=-1)  # each (B, T, d_model) -- split the combined projection back into Q, K, V

        # (B, T, d_model) -> (B, T, n_head, d_k) -> (B, n_head, T, d_k): give each head its own T x d_k slice to attend over
        q = q.view(B, T, self.n_head, self.d_k).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.d_k).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.d_k).transpose(1, 2)

        # scaled dot-product attention scores: (B, n_head, T, d_k) @ (B, n_head, d_k, T) -> (B, n_head, T, T)
        # the 1/sqrt(d_k) scaling keeps dot-product magnitudes ~O(1) regardless of d_k, preventing softmax from saturating into a near-one-hot distribution
        scores = (q @ k.transpose(-2, -1)) / (self.d_k ** 0.5)

        # additive causal mask: position i may only attend to keys j <= i, so future positions are masked to -inf before softmax
        scores = scores.masked_fill(~self.causal_mask[:T, :T], float("-inf"))

        attn = torch.softmax(scores, dim=-1)  # normalize over the key dimension (last axis) -> a distribution per query position
        self.last_attn = attn.detach()  # stashed for attention-analysis tooling (eval-only introspection; no effect on training)
        attn = self.attn_dropout(attn)

        out = attn @ v  # (B, n_head, T, T) @ (B, n_head, T, d_k) -> (B, n_head, T, d_k)

        # undo the head split: (B, n_head, T, d_k) -> (B, T, n_head, d_k) -> (B, T, d_model)
        # contiguous() is required because transpose() only changes strides -- view() below needs a contiguous memory layout
        out = out.transpose(1, 2).contiguous().view(B, T, d_model)

        out = self.out_proj(out)
        return self.resid_dropout(out)


class FeedForward(nn.Module):
    """Position-wise feed-forward: d_model -> d_ff -> d_model with a GELU nonlinearity in between."""

    def __init__(self, config: NepaliTransformerConfig):
        super().__init__()
        self.fc1 = nn.Linear(config.d_model, config.d_ff)  # expand to the wider inner dimension (d_ff = 4*d_model here)
        self.activation = nn.GELU()  # smooth nonlinearity; standard choice for Transformer FFNs over plain ReLU
        self.fc2 = nn.Linear(config.d_ff, config.d_model)  # project back down to d_model so it can be added as a residual
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, d_model) -- applied identically and independently at every position (no cross-position mixing here, unlike attention)
        x = self.fc1(x)
        x = self.activation(x)
        x = self.fc2(x)
        return self.dropout(x)


class TransformerBlock(nn.Module):
    """One decoder block: pre-norm attention sublayer + pre-norm feed-forward sublayer, each wrapped in a residual connection."""

    def __init__(self, config: NepaliTransformerConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.d_model)  # normalizes the *input* to attention (pre-norm), not its output
        self.attn = CausalSelfAttention(config)
        self.ln2 = nn.LayerNorm(config.d_model)  # normalizes the input to the feed-forward sublayer
        self.ffn = FeedForward(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # pre-norm: LayerNorm is applied before each sublayer, and the sublayer's output is added back to the
        # *unnormalized* residual stream `x`. This keeps a clean, unimpeded gradient path through the residual
        # additions across all layers, which is why pre-norm trains more stably than post-norm at deeper stacks
        # (here, n_layer=12) -- post-norm places LayerNorm on the residual path itself, rescaling it every block.
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class NepaliTransformer(nn.Module):
    """Full decoder-only LM: input embedding -> N transformer blocks -> final norm -> output head."""

    def __init__(self, config: NepaliTransformerConfig):
        super().__init__()
        self.config = config
        self.input_embedding = InputEmbedding(config)
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layer)])  # ModuleList, not a plain list, so PyTorch registers each block's parameters
        self.ln_f = nn.LayerNorm(config.d_model)  # final normalization after the last block, before the output head
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=True)

        if config.tie_embeddings:
            # weight tying: point lm_head's weight at the same Parameter object as the input embedding table
            # instead of learning a separate one. Saves vocab_size*d_model params and is a common regularizer
            # (the same matrix maps token->vector for input and vector->token-logit for output).
            self.lm_head.weight = self.input_embedding.token_embedding.weight

        self.apply(self._init_weights)  # nn.Module.apply: recursively calls _init_weights(submodule) on every submodule, including self

        # GPT-2-style residual scaling: the two projections that write directly onto the residual stream
        # (attention's output projection, and the FFN's second linear) get a smaller std, shrunk by
        # 1/sqrt(2*n_layer). Without this, the residual stream's variance grows with depth (each of the
        # n_layer blocks adds two such contributions), which destabilizes training in deeper stacks like ours.
        for name, param in self.named_parameters():
            if name.endswith("out_proj.weight") or name.endswith("fc2.weight"):
                nn.init.normal_(param, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

    def _init_weights(self, module: nn.Module):
        # PyTorch's default nn.Embedding init (std=1) is far too large once that same matrix is reused as the
        # output head via weight tying -- it makes logits huge and the initial loss blow up (see: GPT-2/nanoGPT
        # both override this explicitly). std=0.02 keeps the initial residual stream and logits well-scaled.
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, token_ids: torch.Tensor, targets: torch.Tensor = None):
        # token_ids: (B, T); targets: (B, T) next-token ids, or None at inference time
        x = self.input_embedding(token_ids)  # (B, T, d_model)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)  # (B, T, vocab_size)

        loss = None
        if targets is not None:
            # flatten batch and time dims so cross_entropy treats every position as an independent classification example
            # ignore_index=-100 (F.cross_entropy's default sentinel): lets a caller mask out
            # positions from the loss (e.g. reasoning-finetuning's prompt tokens) by setting their
            # target to -100; never affects pretraining, whose targets are always real token ids 0..vocab_size-1
            loss = F.cross_entropy(logits.view(-1, self.config.vocab_size), targets.view(-1), ignore_index=-100)
        return logits, loss

    def get_num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())  # .parameters() dedupes tied weights automatically (by Parameter identity)
