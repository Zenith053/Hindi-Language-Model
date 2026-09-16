# Bonus (optional) — No-Positional-Embedding Ablation

> **Status: complete.** Pretraining ran to all 15,259 steps (~500M tokens) in a single Kaggle T4
> session on 2026-09-14, and the full eval suite (perplexity/BPB, generation quality, attention
> analysis) has been run and compared against the standard model. §2's prediction was written
> *before* training, deliberately left unedited below, and §4–6 report what was actually found —
> the headline result is that the prediction was largely **wrong**: removing positional embeddings
> hurt far less than expected at this scale, and §6 discusses why.

Chosen language: **Hindi (Model H)**. Rationale: keeping the ablation on the higher-resource
model isolates the effect of removing positional information from the effect of a smaller
corpus — Model L (Nepali) already differs from Model H along a second axis (sinusoidal vs.
learned positional encoding, smaller/more fragmented corpus), so re-using it here would confound
two independent variables.

## 1. Setup

**What changed, what didn't.** [`hindi/model/transformer_hindi_nopos.py`](../hindi/model/transformer_hindi_nopos.py)
defines `HindiTransformerNoPos`, importing `CausalSelfAttention`, `FeedForward`, and
`TransformerBlock` **unchanged** from [`transformer_hindi.py`](../hindi/model/transformer_hindi.py)
— none of them reference position. The only change is `InputEmbedding`: `NoPosInputEmbedding` drops
the `nn.Embedding(block_size, d_model)` position table entirely and passes the token embedding
straight through (plus dropout). Concretely:

```python
# standard (transformer_hindi.py)
tok_emb = self.token_embedding(token_ids)
pos_emb = self.position_embedding(positions)     # learned absolute positional embedding
x = tok_emb + pos_emb

# ablation (transformer_hindi_nopos.py)
x = self.token_embedding(token_ids)              # no positional signal at all
```

Training script ([`train_hindi_nopos.py`](../hindi/train/train_hindi_nopos.py)), configs
([`hindi_model_config_nopos.json`](../hindi/configs/hindi_model_config_nopos.json),
[`hindi_train_config_nopos.json`](../hindi/configs/hindi_train_config_nopos.json)), and Kaggle
notebook ([`kaggle_train_hindi_nopos.ipynb`](../hindi/train/kaggle_train_hindi_nopos.ipynb)) are
otherwise identical to the standard Model H pipeline: **same tokenizer/vocabulary, same
train/val/test data, same `d_model`/`n_layer`/`n_head`/`d_ff`/`dropout`/`block_size`, same AdamW
hyperparameters, LR schedule, `max_steps` (15,259, ~500M tokens), and checkpoint/resume
mechanics.** This is a controlled ablation — positional embedding is the only independent
variable.

| | Model H (standard) | Model H (no-pos ablation) |
|---|---:|---:|
| Positional embedding | Learned absolute | **None** |
| Trainable parameters | 25,242,640 | 25,144,336 (−98,304 = `block_size × d_model`, the removed position table) |
| Everything else (data, tokenizer, `d_model`/`n_layer`/`n_head`/`d_ff`, optimizer, schedule, `max_steps`) | identical | identical |

(As a sanity check: 25,144,336 is exactly Model L's (Nepali) parameter count too — Model L's
sinusoidal encoding is also parameter-free, so both variants with zero learned positional
parameters land on the same total, per [`Phase3_Report.md`](Phase3_Report.md)'s Model H/L table.)

Eval scripts ([`evaluate_lm_hindi_nopos.py`](../hindi/eval/evaluate_lm_hindi_nopos.py),
[`generate_hindi_nopos.py`](../hindi/eval/generate_hindi_nopos.py),
[`attention_analysis_hindi_nopos.py`](../hindi/eval/attention_analysis_hindi_nopos.py)) mirror the
standard Model H eval scripts exactly (same held-out sets, same random seed for sampling, same
metrics), so results are directly comparable. `compare_positional_ablation_hindi.py` then loads
both models' output JSONs and produces the overlay figures in §3–5.

## 2. Prediction (written before training)

Self-attention has no intrinsic notion of token order: `Attention(Q, K, V) = softmax(QK^T /
√d_k + M) V` computes each query's output as a weighted sum over value vectors, where the weights
come from content similarity (`Q·K`) alone. Permute two input tokens and permute the corresponding
rows of `Q`, `K`, `V` identically — the attention output permutes the same way. The only thing
breaking full permutation symmetry without positional embeddings is the **causal mask** `M`,
which tells a query "you may see these `t` preceding tokens" — but not *which* positions they came
from, nor their order relative to each other beyond the mask's coarse "before/after" cut.

Concretely, we expected:
- **Substantially higher perplexity / BPB.** Hindi (like most languages) is heavily
  order-dependent — word order, agreement, and morphology all encode meaning positionally. A model
  that sees only *which* tokens preceded the current one, never *where*, loses a large source of
  predictive signal.
- **Degraded generation quality and coherence.** BLEU/chrF/ROUGE-L against real continuations
  should drop, and qualitative samples should show word-order errors or incoherent phrase
  ordering that the standard model doesn't make.
- **Attention pattern changes.** The standard model's local/positional heads (heads with low mean
  attention distance, per `attention_analysis_hindi.py`) rely on knowing relative offsets between
  query and key positions. Without a positional embedding, we'd expect fewer heads specializing in
  short local windows and a shift toward attending based on token identity/content — plausibly
  *higher* entropy (more diffuse attention) since there's no positional cue to sharpen toward.
- **Not total collapse.** The causal mask alone still lets the model learn a crude notion of
  "how much context exists so far" (via the *count* of visible tokens affecting normalization
  through LayerNorm and the attention softmax's denominator), and bag-of-tokens-style predictions
  (e.g. topic/vocabulary continuity) should remain learnable. The failure mode is losing
  *order*-dependent structure, not losing language modeling entirely.

As §4–6 show, the first two predictions were **substantially overstated** — the actual gap in
every one of these metrics is small, not "substantial." The last point (not total collapse) was
correct, but for reasons stronger than anticipated: the causal mask leaks more usable positional
information than this prediction credited it for (see §6).

## 3. Pretraining loss curve

Trained the full 15,259 steps (~500M tokens) in one uninterrupted Kaggle T4 session (no
resume needed) — see `hindi/logs/train_hindi_nopos.log`. Final validation: `val_loss=3.5535,
val_ppl=34.94` at step 15,259.

![Pretraining loss, standard vs. ablation](figures/ablation_loss_curves.png)

The two validation-loss curves track each other closely for the entire run, not just at
convergence — the no-pos model isn't "catching up late," it learns at essentially the same rate
throughout.

## 4. Intrinsic LM and generation metrics

![Test perplexity and bits-per-byte, standard vs. ablation](figures/ablation_ppl_bpb.png)
![Generation-quality metrics by decoding strategy, standard vs. ablation](figures/ablation_generation_metrics.png)

| | Model H (standard) | Model H (no-pos ablation) | Δ (relative) |
|---|---:|---:|---:|
| Test cross-entropy (nats) | 3.4944 | 3.5270 | +0.9% |
| Test perplexity | 32.93 | 34.02 | +3.3% |
| Test bits-per-byte | 0.5311 | 0.5369 | +1.1% |
| BLEU (greedy) | 0.885 | 1.188 | (both near floor; not meaningfully different) |
| chrF (greedy) | 11.50 | 12.10 | (both near floor; not meaningfully different) |
| ROUGE-L F1 (greedy) | 0.0033 | 0.0197 | (both near floor; not meaningfully different) |
| Distinct-2 (greedy) | 0.2511 | 0.2658 | (not meaningfully different) |
| Repetition rate (greedy) | 0.4795 | 0.4936 | (not meaningfully different) |

**Perplexity/BPB moved in the predicted direction but only slightly** — a ~3% relative perplexity
increase, not the large gap the prediction anticipated. **Generation-quality metrics moved
essentially not at all** — every decoding strategy (greedy, temp 0.5/1.0/1.5) gives near-identical
BLEU/chrF/ROUGE-L/diversity/repetition numbers between the two models (full breakdown in
`report/ablation_comparison_summary.json`). Both models also share the *same* greedy-decoding
failure mode — long repeated n-gram loops — which is a known small-LM artifact independent of
positional embeddings, not something this ablation introduced.

Reading the qualitative samples directly (`hindi/eval/generation_eval_hindi_nopos.json` vs.
`generation_eval_hindi.json`) confirms this isn't a metric-averaging illusion: the no-pos model's
generated Hindi is still **grammatically well-ordered** at the sentence level — correct
postpositions, correct verb-final structure, coherent local phrasing — not scrambled word salad.
Example (no-pos, greedy): *"...टर्बिनिया का निर्माण 1800 में किया गया था और 1800 में इसे टर्बिनिया
के नाम से जाना जाता था..."* — fluent, well-formed Hindi, word order intact.

## 5. Attention analysis

![Attention heatmaps, no-positional-embedding model](figures/hindi_nopos_attention_heatmaps.png)
![Attention entropy & distance, no-positional-embedding model](figures/hindi_nopos_attention_entropy_distance.png)
![Attention entropy & distance, standard vs. ablation overlay](figures/ablation_attention_entropy_distance.png)

Per-layer mean (averaged across heads):

| | Standard — mean entropy (nats) | No-pos — mean entropy (nats) | Standard — mean distance (positions) | No-pos — mean distance (positions) |
|---|---:|---:|---:|---:|
| Averaged over all 12 layers | 1.777 | **1.902** | 6.709 | **6.091** |

**Entropy rose modestly** (as predicted) — attention is somewhat more diffuse without positional
embeddings to sharpen toward specific offsets, most visibly in early-to-mid layers (layers 2–3:
2.05→2.29 and 2.02→2.27 nats). **Mean attention distance did *not* rise** — if anything it's
slightly *lower* on average (6.71→6.09). This contradicts the naive intuition that losing position
would push heads toward longer-range, more content-based search; instead attention stayed roughly
as local as before, just fuzzier within that local window. This is consistent with §6's
explanation: positional information isn't purely absent, it's implicitly reconstructed from the
causal mask's structure, which most directly supports *local* "recency" patterns (attending to
what came a few tokens back) rather than precise long-range offset targeting.

## 6. Conclusion: why the damage was so much smaller than predicted

The headline finding is a **negative result relative to the prediction**: at this model scale
(~25M params) and training budget (~500M tokens), removing positional embeddings from Hindi Model H
produced a small (~3% relative) perplexity increase, an essentially unchanged generation-quality
profile, and a modest (not dramatic) shift in attention entropy — not the "substantially degraded"
outcome §2 predicted. Three factors explain this, discussed with the user during this ablation and
worth stating plainly here:

1. **The causal mask itself is a weak but real implicit positional signal**, specific to causal
   (not bidirectional) decoders. Position 0 sees exactly 1 token; position 255 sees 256. That
   systematic difference in *how much and which* context is visible at each step lets a causal
   transformer partially reconstruct "where am I in the sequence" from the causal mask's structure
   alone, with zero explicit position embedding required. This is a known effect for causal LMs
   specifically — it does not apply to bidirectional/encoder architectures, where every position
   sees identical context regardless of location.
2. **Next-token prediction is dominated by content statistics.** Most of cross-entropy loss
   reduction comes from vocabulary co-occurrence and local phrase patterns that show up in *token
   identity*, not precise offset — genuinely order-*sensitive* predictions are a real but
   comparatively small slice of total predictive mass, so losing precision there barely moves
   aggregate perplexity even though it may still matter for specific constructions.
3. **Hindi's relatively flexible word order** (case-marking postpositions carry a lot of the
   grammatical-role information that a strict-word-order language like English encodes purely
   positionally) makes this specific ablation cheaper on this specific language than it might be
   elsewhere — a plausible direction for future work would be repeating this ablation on a more
   rigidly word-order-dependent language and comparing the gap.

None of this means positional embeddings are useless — the gap is real, consistently in the
expected direction across all three intrinsic metrics (loss, perplexity, BPB), and the attention
entropy shift shows the network's internal behavior did change. It means that at this scale, for
this language, positional embeddings are a genuine but *small* contributor to next-token
prediction quality — the bulk of what a ~25M-parameter Hindi LM learns is carried by content
statistics and the causal mask's implicit structure, not by knowing exact token positions.
