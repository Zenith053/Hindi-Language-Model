# Hindi — Model H (Phase 2)

Decoder-only (GPT-style) Transformer for the Hindi monolingual LM, built from primitive PyTorch
layers only (`nn.Linear`, `nn.Embedding`, `nn.LayerNorm`, `nn.Dropout`) — no `nn.Transformer*`,
no HuggingFace model classes. Shares no code, data, tokenizer, or weights with `nepali/`.

## Architecture

[`model/transformer_hindi.py`](model/transformer_hindi.py), config at
[`configs/hindi_model_config.json`](configs/hindi_model_config.json).

| Component | Value |
|---|---|
| Vocabulary size | 10,000 (SentencePiece Unigram, from Phase 1) |
| Context length (`block_size`) | 256 |
| Model dimension (`d_model`) | 384 |
| Layers (`n_layer`) | 12 |
| Attention heads (`n_head`) | 6 (head dim `d_k = 64`) |
| Feed-forward dimension (`d_ff`) | 1536 (4× `d_model`) |
| Dropout | 0.1 |
| Positional embedding | Learned absolute |
| Weight tying | Input embedding ↔ output head |
| **Trainable parameters** | **25,242,640 (~25.24M)** |

### Why depth over width

An earlier, wider/shallower option (`d_model=512, n_layer=6, n_head=8, d_ff=2048`, ~24.2M params)
was traded for the narrower/deeper config above. Reasons:

- **Head dimension is unchanged.** Both options keep `d_k = d_model / n_head = 64`, the standard
  head size used across the GPT-2/GPT-3 family — narrowing `d_model` doesn't cost attention
  quality as long as `d_k` is preserved.
- **Depth favors compositional reasoning.** Phase 3 finetunes this model on chained comparison
  tasks (`A>B, B>C ⇒ ?`), where more sequential layers generally help more than more width at this
  parameter scale — each layer adds a step of composition.
- **Precedented shape.** 12 layers at half GPT-2-small's width is essentially GPT-2-small's proven
  depth (`d_model=768, n_layer=12, n_head=12`), scaled down — known to train stably with pre-norm.
- **Closer to the 25M target.** ~25.24M (+0.9%) vs. ~24.18M (−3.3%) for the wider option.

### Why learned absolute positional embeddings (not RoPE / sinusoidal)

Simplest to implement and explain — a lookup table indexed by absolute position, added to the
token embedding. Trade-off: the maximum sequence length is hard-capped at `block_size=256` (the
positional table has no entries beyond that), unlike RoPE which extrapolates further. This was an
explicit, deliberate choice, and it also makes the assignment's optional bonus ablation ("no
positional embeddings") trivial — just skip adding the positional term.

### Forward pass, stage by stage

1. **Input representation** (`InputEmbedding`) — token embedding + learned positional embedding,
   summed, dropout applied.
2. **Multi-head causal self-attention** (`CausalSelfAttention`) — combined QKV projection, reshaped
   into `n_head` subspaces of dim `d_k`, scaled dot-product attention (`softmax(QKᵀ/√d_k + mask)V`)
   with an explicit lower-triangular causal mask, output projection, dropout on both attention
   probabilities and the sublayer output.
3. **Feed-forward** (`FeedForward`) — `d_model → d_ff → d_model` with GELU, applied per-position.
4. **Transformer block** (`TransformerBlock`) — pre-norm: `LayerNorm` before each sublayer, residual
   add around both. Pre-norm was chosen over post-norm because it keeps an unimpeded gradient path
   through the residual stream across all 12 layers, which is more stable for deeper stacks.
5. **Output head** (`HindiTransformer`) — final `LayerNorm`, then a linear projection to vocabulary
   logits, tied to the input embedding weight.

### Weight initialization

PyTorch's default `nn.Embedding` init (`std=1`) is far too large once that matrix is reused as the
output head via weight tying — it was empirically caught here: loss at random init was **222.8**
instead of the expected `ln(10000) ≈ 9.21`. Fixed with an explicit `_init_weights` pass
(`std=0.02` for all `Linear`/`Embedding` weights, zero bias — the standard GPT-2/nanoGPT scheme),
plus GPT-2-style residual scaling (`std=0.02/√(2·n_layer)`) on the two projections that write
directly onto the residual stream (attention's output projection, the FFN's second linear), so the
residual stream's variance doesn't grow with depth. After the fix, random-init loss is **9.29**,
matching the `ln(vocab_size)` expectation.

### Empirical correctness checks

- **Parameter count**: `model.get_num_params()` reports 25,242,640, matching the hand-computed
  breakdown (tied weights are deduped automatically by `nn.Module.parameters()`).
- **Causal masking**: verified that perturbing the last token in a sequence changes only that
  position's logits — max logit difference at earlier positions is exactly `0.0`, confirming no
  future-token leakage.

## Training compute

Local GPU (GTX 1650 Ti, 4GB) is used only to smoke-test the architecture (forward/backward,
checkpoint save/resume) on tiny slices — not for the real ~500M-token pretraining run, which
happens on **Kaggle**. See `train/` (once added) for the training loop, and the top-level
`README.md` for Google Drive checkpoint links once training completes.

### Checkpointing (Kaggle)

Kaggle GPU sessions hard-cap at ~9–12h and can die abruptly mid-run, so a multi-session pretraining
run depends on checkpoint/resume working correctly:

- Checkpoints save every N steps (step-based, not time-based), atomically (temp file + rename), to
  `/kaggle/working/checkpoints/`, containing model weights, optimizer state, scheduler state,
  current step, config, and RNG state.
- The training script pushes that checkpoint directory as a new Kaggle Dataset version
  automatically via the `kaggle` API (using an API token from a Kaggle Secret), so a following
  session can resume by attaching the latest dataset version as input.
- Resume logic checks the writable checkpoint dir first (mid-session resume), then falls back to a
  read-only `/kaggle/input/...` mount from a prior session (cross-session resume).
