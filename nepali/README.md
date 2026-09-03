# Nepali — Model L (Phase 2)

Decoder-only (GPT-style) Transformer for the Nepali monolingual LM, built from primitive PyTorch
layers only (`nn.Linear`, `nn.Embedding`, `nn.LayerNorm`, `nn.Dropout`) — no `nn.Transformer*`,
no HuggingFace model classes. Shares no code, data, tokenizer, or weights with `hindi/`.

## Architecture

[`model/transformer_nepali.py`](model/transformer_nepali.py), config at
[`configs/nepali_model_config.json`](configs/nepali_model_config.json).

Same shape as Model H (`hindi/`) — `d_model=384, n_layer=12, n_head=6, d_ff=1536, block_size=256`
— with one deliberate difference: **fixed sinusoidal positional encoding** instead of a learned
positional embedding table.

| Component | Value |
|---|---|
| Vocabulary size | 10,000 (SentencePiece Unigram, from Phase 1) |
| Context length (`block_size`) | 256 |
| Model dimension (`d_model`) | 384 |
| Layers (`n_layer`) | 12 |
| Attention heads (`n_head`) | 6 (head dim `d_k = 64`) |
| Feed-forward dimension (`d_ff`) | 1536 (4× `d_model`) |
| Dropout | 0.1 |
| Positional embedding | **Sinusoidal (fixed, non-learned)** |
| Weight tying | Input embedding ↔ output head |
| **Trainable parameters** | **25,144,336 (~25.14M)** |

### Why sinusoidal here, learned absolute for Hindi

Model H (`hindi/`) uses a learned absolute positional embedding table. Model L uses the original
Transformer sinusoidal scheme instead:

```
PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
```

precomputed once as a `(block_size, d_model)` buffer and added to the token embedding. It has
**zero learnable parameters** — the entire gap between the two models' param counts
(25,242,640 − 25,144,336 = 98,304) is exactly `block_size × d_model`, the size of the positional
table Hindi has to learn and Nepali doesn't.

Trade-offs versus learned absolute: sinusoidal encodings generalize somewhat better to sequence
positions beyond `block_size` at inference time (the formula is defined for any position, not just
a fixed lookup table), at the cost of the model having to learn to use a fixed, non-adaptive
signal rather than one shaped by training. Using two different schemes across Model H and Model L
is intentional — nothing in the assignment requires identical architectures across languages
(only independent data/tokenizer/weights), and it gives a genuine comparison point for Phase 3's
attention analysis (whether a learned vs. fixed positional signal changes what heads specialize
in).

### Forward pass, stage by stage

Identical to Model H except for step 1:

1. **Input representation** (`InputEmbedding`) — token embedding + fixed sinusoidal positional
   encoding (`SinusoidalPositionalEncoding`, precomputed at construction, stored as a non-persistent
   buffer), summed, dropout applied.
2. **Multi-head causal self-attention** (`CausalSelfAttention`) — combined QKV projection, reshaped
   into `n_head` subspaces of dim `d_k`, scaled dot-product attention
   (`softmax(QKᵀ/√d_k + mask)V`) with an explicit lower-triangular causal mask, output projection,
   dropout on both attention probabilities and the sublayer output.
3. **Feed-forward** (`FeedForward`) — `d_model → d_ff → d_model` with GELU, applied per-position.
4. **Transformer block** (`TransformerBlock`) — pre-norm: `LayerNorm` before each sublayer, residual
   add around both, for the same depth-stability reasons as Model H.
5. **Output head** (`NepaliTransformer`) — final `LayerNorm`, then a linear projection to
   vocabulary logits, tied to the input embedding weight.

### Weight initialization

Same fix as Model H (see [`hindi/README.md`](../hindi/README.md#weight-initialization) for the
full root-cause writeup): `nn.Embedding`'s PyTorch default init (`std=1`) is far too large once
reused as the output head via weight tying. Fixed with `std=0.02` init on all `Linear`/`Embedding`
weights, zero bias, plus GPT-2-style residual scaling (`std=0.02/√(2·n_layer)`) on
`out_proj.weight` and `fc2.weight`. The sinusoidal positional table isn't touched by this fix since
it's a fixed buffer, not a learned `nn.Embedding`.

### Empirical correctness checks

- **Parameter count**: `model.get_num_params()` reports 25,144,336, matching the hand-computed
  breakdown and the expected 98,304-parameter gap versus Model H.
- **Loss at random init**: 9.29, matching the `ln(10000) ≈ 9.21` expectation (confirms the weight
  init fix carries over correctly with a fixed rather than learned positional term).
- **Sinusoidal table sanity check**: `pe[0]` (position 0) is `[0, 1, 0, 1, ...]`, exactly matching
  `sin(0)=0` on even channels and `cos(0)=1` on odd channels — confirms the formula is implemented
  correctly, not just shaped correctly.
- **Causal masking**: verified that perturbing the last token in a sequence changes only that
  position's logits — max logit difference at earlier positions is exactly `0.0`.

## Training compute

Same plan as Model H — local GPU (GTX 1650 Ti, 4GB) for architecture smoke-testing only, real
~500M-token pretraining on **Kaggle**. See [`hindi/README.md`](../hindi/README.md#checkpointing-kaggle)
for the Kaggle checkpointing design (step-based atomic saves, Kaggle API dataset-version push,
dual read-only/writable resume paths) — identical approach here, independent weights/checkpoints.
