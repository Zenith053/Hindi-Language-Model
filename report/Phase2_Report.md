# LMA Phase 2 — Model Implementation, Pretraining, and Evaluation

Two independent, from-scratch decoder-only Transformer language models — **Hindi** (`hindi/`,
Model H) and **Nepali** (`nepali/`, Model L) — implemented, pretrained on ~500M tokens each, and
evaluated. No shared code, data, tokenizer, or weights between the two languages at any stage.

## 1. Architecture

Both models are built from primitive PyTorch layers only (`nn.Linear`, `nn.Embedding`,
`nn.LayerNorm`, `nn.Dropout`) — no `nn.Transformer*`, no HuggingFace model classes. Full
implementation details, design rationale, and empirical correctness checks (parameter counts,
causal-masking verification, weight-init bug/fix) are in [`hindi/README.md`](../hindi/README.md)
and [`nepali/README.md`](../nepali/README.md).

| | Model H (Hindi) | Model L (Nepali) |
|---|---:|---:|
| Vocabulary size | 10,000 | 10,000 |
| Context length (`block_size`) | 256 | 256 |
| Model dimension (`d_model`) | 384 | 384 |
| Layers (`n_layer`) | 12 | 12 |
| Attention heads (`n_head`) | 6 (`d_k=64`) | 6 (`d_k=64`) |
| Feed-forward dimension (`d_ff`) | 1536 | 1536 |
| Positional embedding | Learned absolute | Sinusoidal (fixed) |
| Weight tying | Yes | Yes |
| **Trainable parameters** | **25,242,640** | **25,144,336** |

The one deliberate architectural difference — learned absolute positional embeddings for Model H
vs. fixed sinusoidal encoding for Model L — accounts for the entire parameter-count gap
(`98,304 = block_size × d_model`, the learned position table Model H has and Model L doesn't). This
was a deliberate choice to give the attention analysis (Section 5) a genuine comparison point,
not an oversight — nothing in the assignment requires identical architectures across languages,
only independent data/tokenizer/weights.

## 2. Pretraining

Trained on Kaggle (T4 GPU) using AdamW (β₂=0.95), a linear-warmup/cosine-decay learning-rate
schedule, gradient clipping, mixed precision, and step-based checkpointing. Full recipe in
[`hindi/train/train_hindi.py`](../hindi/train/train_hindi.py) /
[`nepali/train/train_nepali.py`](../nepali/train/train_nepali.py).

| | Model H | Model L |
|---|---:|---:|
| Training tokens (target ~500M) | 500,006,912 | 500,006,912 |
| Optimizer steps | 15,259 | 15,259 |
| Batch size × grad accum × block size | 32 × 4 × 256 | 32 × 4 × 256 |
| Peak / min learning rate | 3e-4 / 3e-5 | 3e-4 / 3e-5 |
| Warmup steps | 300 | 300 |
| Wall-clock (Kaggle T4) | ~4.2 hours | ~4.2 hours |
| Final train loss | 3.494 | 4.148 |
| Final val loss | 3.489 | 4.157 |

![Hindi Model H pretraining loss curve](figures/hindi_loss_curve.png)
![Nepali Model L pretraining loss curve](figures/nepali_loss_curve.png)

Both runs completed their full training schedule in a single Kaggle session (no interruption, so
the checkpoint-resume path — while implemented and independently smoke-tested locally, see the
per-language READMEs — was not actually exercised for the final runs). Both curves show smooth,
stable convergence with train and validation loss tracking closely throughout, consistent with
the ~27:1 training-tokens-to-parameters ratio making overfitting unlikely at this scale.

## 3. Intrinsic language-modeling evaluation

Cross-entropy, perplexity, and bits-per-byte (BPB) on the held-out **test** split — kept
completely separate from both training and the periodic validation checks throughout, so these
are the first and only numbers computed on this data.

*[PENDING — evaluation running: `hindi/eval/evaluate_lm_hindi.py`, `nepali/eval/evaluate_lm_nepali.py`]*

| | Model H | Model L |
|---|---:|---:|
| Test cross-entropy (nats) | TBD | TBD |
| Test perplexity | TBD | TBD |
| Bits-per-byte | TBD | TBD |

## 4. Generation quality

Greedy decoding and temperature sampling (0.5 / 1.0 / 1.5) from 100 held-out test-document
prefixes (64 tokens of context, 64 tokens generated), scored against each document's actual
continuation.

*[PENDING — evaluation running: `hindi/eval/generate_hindi.py`, `nepali/eval/generate_nepali.py`]*

### 4.1 BLEU / chrF / ROUGE-L

TBD table per decoding strategy, per language.

### 4.2 Diversity and repetition diagnostics

TBD: repetition rate, Distinct-1/2 per decoding strategy, per language.

### 4.3 Qualitative samples

TBD: a few greedy and temp=1.0 generations alongside their prefixes and true continuations.

## 5. Attention analysis

Extracted directly from the trained models' own forward pass (`CausalSelfAttention.last_attn`,
stashed for introspection — no effect on training). Heatmaps show one early layer (0) and one
late layer (11), across the first 3 of 6 heads, for one held-out test sentence each.

![Hindi Model H attention heatmaps](figures/hindi_attention_heatmaps.png)
![Nepali Model L attention heatmaps](figures/nepali_attention_heatmaps.png)

![Hindi Model H attention entropy and mean distance by layer/head](figures/hindi_attention_entropy_distance.png)
![Nepali Model L attention entropy and mean distance by layer/head](figures/nepali_attention_entropy_distance.png)

**Observations (Model H)**: several heads (e.g. layer 0 head 0, layer 11 head 0) show a strong,
consistent spike of attention weight on position 0 regardless of query position — a well-documented
"attention sink" pattern also seen in larger Transformers, where a fixed early token acts as a
default/no-op target when a head has nothing more specific to attend to. Other heads (e.g. layer 0
head 1, layer 11 head 1) instead concentrate sharply on one particular *content* position partway
through the sequence and hold that focus across many later query positions, suggesting a
content-based rather than purely positional attention pattern. Full per-head entropy/mean-distance
numbers are in `hindi/eval/attention_analysis_hindi.json`.

**Observations (Model L)**: TBD — pending closer comparison once Model L's heatmaps and entropy
numbers are reviewed side by side with Model H's.

**Learned vs. fixed positional encoding**: TBD — a direct comparison of whether Model H's learned
absolute embeddings vs. Model L's sinusoidal encoding visibly changes head specialization (this was
the deliberate purpose of using two different schemes, see Section 1).

## 6. Resource-level comparison

Model H (Hindi) achieves substantially lower loss/perplexity than Model L (Nepali) despite
identical architecture scale, training-token budget, and optimizer/schedule — final validation
perplexity **32.74 (H) vs. 63.91 (L)**, roughly a 2x gap. Candidate explanations, from what is
already known about the two corpora and pipelines (Phase 1 report, `report/Report.md`):

1. **Tokenizer fertility**: Model L's tokenizer has fertility 1.4667 vs. Model H's 1.4067 — each
   Nepali token carries slightly less information on average, which can make next-token prediction
   inherently harder.
2. **Source composition**: the Nepali corpus draws from 12 sources (9.48M documents total),
   dominated by large bulk web corpora (`sangraha`, `indiccorp`); the Hindi corpus draws from 8
   sources (2.80M documents) with a larger proportional share from more curated sources (Wikipedia,
   Wikisource). More numerous but shorter/more fragmented documents can mean more document-boundary
   transitions and noisier signal per token.
3. **A genuine confound worth disclosing**: Model L's sinusoidal positional encoding (vs. Model H's
   learned absolute) was a deliberate architecture choice for comparison purposes (Section 1), but
   it means this H-vs-L result isn't perfectly controlled for architecture — some of the gap could
   partly reflect that choice rather than purely the data/language difference.

TBD: revisit this section once the generation-quality and attention-analysis results for both
languages are complete, to check whether the same H > L pattern holds across BLEU/chrF/ROUGE-L and
diversity metrics, or whether it's specific to the intrinsic LM metrics.

## 7. Deliverables checklist

- [x] Transformer implementation (MHA, positional embeddings, causal mask) — both languages
- [x] Model configuration files (H and L)
- [x] Parameter counts, training scripts
- [ ] Drive links to checkpoints — pending upload
- [x] Training logs and loss curves
- [ ] PPL/BPB tables — pending
- [ ] BLEU, chrF, ROUGE-L results — pending
- [ ] Generated samples and diversity/repetition stats — pending
- [x] Attention heatmaps plus entropy/distance summaries
- [ ] Resource-level comparison write-up — draft above, pending final numbers
