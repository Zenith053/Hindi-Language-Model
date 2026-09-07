# LMA Phase 2 — Model Implementation, Pretraining, and Evaluation

Two independent, from-scratch decoder-only Transformer language models — **Hindi** (`hindi/`,
Model H) and **Nepali** (`nepali/`, Model L) — implemented, pretrained on ~500M tokens each, and
evaluated. No shared code, data, tokenizer, or weights between the two languages at any stage.

## Submission links

- **GitHub repository (branch `phase2`):** https://github.com/CL3-410/individual-project-Zenith053/tree/phase2
- **Kaggle pretraining notebook — Model H (Hindi):** https://www.kaggle.com/code/peeyushprashant/notebookb2f7ddb5ef
- **Kaggle pretraining notebook — Model L (Nepali):** https://www.kaggle.com/code/peeyushprashant/notebook02f7f43afe
- **Google Drive — pretrained checkpoints (`checkpoint.pt`, Model H & Model L):** https://drive.google.com/drive/u/0/folders/1Bhsjh5UeeqFafXt25KyMT5bbckCPSVJx
- **Google Drive — Phase 1 datasets & tokenized corpora:** https://drive.google.com/drive/folders/1TMDi6dwRRbXGT1YDR4Edruh8nqgzgjJb?usp=drive_link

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

## 2. Pretraining Methodology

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
are the first and only numbers computed on this data. Computed as a single deterministic pass over
every non-overlapping 256-token window in the test stream (`hindi/eval/evaluate_lm_hindi.py`,
`nepali/eval/evaluate_lm_nepali.py`), unlike training's random-window sampling.

| | Model H | Model L |
|---|---:|---:|
| Test cross-entropy (nats) | 3.4944 | 4.1747 |
| Test perplexity | 32.93 | 65.02 |
| Bits-per-byte | **0.5311** | **0.5123** |
| Bytes per token (tokenizer) | 9.49 | 11.76 |

**The BPB result is the most important number in this section, and it changes the interpretation
of the raw perplexity gap.** Perplexity alone makes Model L look roughly 2x worse than Model H.
But BPB — bits needed per *byte of the original text*, independent of how each tokenizer chops
that text up — is nearly identical between the two, with Model L's actually marginally *lower*
(0.5123 vs. 0.5311). This is exactly the comparability problem the assignment names BPB as the fix
for ("to make the two languages more comparable when tokenizers differ"): Model L's tokenizer
groups substantially more raw bytes into each token (11.76 vs. 9.49 bytes/token) than Model H's,
so each Nepali token is a harder next-token-prediction problem on its face, without that meaning
the model is actually worse at compressing/predicting the underlying text. A meaningful share of
the apparent H-vs-L perplexity gap is a tokenization-granularity artifact rather than a pure
language-modeling-quality gap — see Section 6 for the full resource-comparison discussion this
motivates.

## 4. Generation Quality Evaluation

Greedy decoding and temperature sampling (0.5 / 1.0 / 1.5) from 100 held-out test-document
prefixes (64 tokens of context, 64 tokens generated), scored against each document's actual
continuation (`hindi/eval/generate_hindi.py`, `nepali/eval/generate_nepali.py`).

### 4.1 Automatic Metrics: BLEU, chrF, and ROUGE-L

**Model H (Hindi)**

| Strategy | BLEU | chrF | ROUGE-L (F1) |
|---|---:|---:|---:|
| Greedy | 0.885 | 11.50 | 0.0033 |
| Temp 0.5 | 1.416 | 15.79 | 0.0029 |
| Temp 1.0 | 0.423 | 17.02 | 0.0051 |
| Temp 1.5 | 0.099 | 17.15 | 0.0000 |

**Model L (Nepali)**

| Strategy | BLEU | chrF | ROUGE-L (F1) |
|---|---:|---:|---:|
| Greedy | 0.715 | 10.56 | 0.0067 |
| Temp 0.5 | 1.184 | 14.36 | 0.0067 |
| Temp 1.0 | 0.944 | 19.73 | 0.0000 |
| Temp 1.5 | 0.110 | 19.87 | 0.0000 |

**Why these numbers are near zero, and why that's expected rather than a failure**: BLEU and
ROUGE-L are n-gram-overlap metrics built for tasks with an essentially unique correct answer (e.g.
translation), where the reference is close to *the* right output. Open-ended continuation has no
such single right answer — a coherent, on-topic continuation that happens to phrase things
differently from the one specific continuation that followed in the original document is not
wrong, but it will show near-zero n-gram overlap regardless. Both metrics are therefore
**uninformative in absolute terms** here; at best their *relative* ordering across strategies is
weakly informative. **chrF (character-n-gram based) is somewhat more informative** — it credits
partial/morphological overlap rather than requiring exact word-level n-gram matches, which matters
for morphologically rich Indic languages, and it does show a sensible trend: chrF rises from greedy
through temp 1.0/1.5 for both languages, tracking the qualitative improvement in fluency described
in 4.3, whereas BLEU actually *falls* with temperature (as expected — more random sampling
diverges further from the one specific reference continuation, even as the text itself gets more
natural).

### 4.2 Diversity and Repetition Analysis

**Model H (Hindi)**

| Strategy | Repetition rate | Distinct-1 | Distinct-2 | Avg. length |
|---|---:|---:|---:|---:|
| Greedy | 0.4795 | 0.126 | 0.251 | 47.0 |
| Temp 0.5 | 0.2304 | 0.209 | 0.517 | 50.7 |
| Temp 1.0 | 0.0114 | 0.385 | 0.870 | 54.6 |
| Temp 1.5 | 0.0008 | 0.537 | 0.982 | 58.8 |

**Model L (Nepali)**

| Strategy | Repetition rate | Distinct-1 | Distinct-2 | Avg. length |
|---|---:|---:|---:|---:|
| Greedy | 0.3265 | 0.160 | 0.291 | 32.5 |
| Temp 0.5 | 0.1555 | 0.270 | 0.578 | 35.5 |
| Temp 1.0 | 0.0059 | 0.446 | 0.920 | 52.7 |
| Temp 1.5 | 0.0002 | 0.561 | 0.989 | 61.7 |

This is a textbook, correctly-reproduced decoding-strategy tradeoff for both models: **greedy
decoding collapses into visible repetition loops** (repetition rate 33-48%, lowest diversity),
while **higher temperature trades a small amount of coherence for a large reduction in
repetition** and much higher lexical diversity — by temp=1.5, repetition is essentially eliminated
(<0.1% for both languages) and Distinct-2 approaches 1.0 (almost every bigram generated is unique).
Model H shows a consistently higher greedy repetition rate than Model L (48.0% vs. 32.7%); combined
with the qualitative example in 4.3, this looks like Model H's greedy mode gets stuck in
short repeated phrase loops slightly more readily, though both models show the same overall
pattern and both fully resolve it at higher temperatures.

### 4.3 Qualitative Sample Analysis

**Model H (Hindi), greedy — visible repetition loop** (illustrates the 48% repetition rate above):

> **Prefix**: करुवन्नूर नदी (Karuvannur River) भारत के केरल राज्य के त्रिस्सूर ज़िले में बहने वाली एक नदी है। यह कुरुमाली नदी और मनली नदी के संगम से बनती है। मार्ग...
> **Generated**: नदियों में से एक है, जो कि एक नदी है। यह नदी के किनारे बसा हुआ है। यह नदी का एक भाग है। यह नदी के किनारे बसा हुआ है। यह नदी का एक भाग है। यह नदी के कि...

**Model H (Hindi), temp=1.0 — coherent, on-topic, no repetition**:

> **Prefix**: अभी कुछ स्वास्थ्य समाचारों का समय है। दाद एक आम वायरस है जो चेचक से संबंधित है। यदि इसका ठीक से इलाज नहीं किया जाता है तो यह दर्दनाक और संक्रामक हो सक...
> **Generated**: और मृत्यु का कारण बना रहेगा। तथ्य पत्रक बीएमओ टेंपरेचर टीम के सदस्यों को चेचक वायरस से लड़ने पर विचार करने और अपना घर लौटना चाहिए। उस दिन चेचक वायरस थ...

**Model L (Nepali), greedy — coherent continuation of a political/news topic**:

> **Prefix**: उनले भने, 'निर्वाचन आयोगलाई संवैधानिक हैसियत संविधानले दिएको छ ।' प्रतिनिधिसभाको बुधबारको दोस्रो बैठकमा सभामुखसँग समय लिएर बोल्दै अर्थमन्त्री महतले भय...
> **Generated**: गरेको भन्दै उनले निर्वाचन आचारसंहिताको पालना गर्न आग्रह गरे । उनले भने, 'संविधानको पालना गर्न निर्वाचन आयोगलाई निर्देशन दिने हो भने निर्वाचन आचारसंहित...

**Model L (Nepali), temp=1.0 — coherent, stays on the same economic-policy topic**:

> **Prefix**: माघ १७, माघ (अस) । अर्थमन्त्री डा रामशरण महतले देश विकासका लागि लेखापरीक्षण व्यवसाय विश्वसनीय हुनपर्नेमा जोड दिएका छन् । नेपाल चार्टर्ड एकाउण्टेण्ट्स...
> **Generated**: मुलुक भएकाले विकासशील मुलुक निर्माणका लागि आवश्यक बजेटको व्यवस्था गर्न आवश्यक रहेको बताए । उनले भने, 'नेपालले विकासशील मुलुक निर्माणका लागि आवश्यक बजे...

Both models, at temp=1.0, produce grammatically well-formed, topically coherent continuations that
plausibly extend the prefix's subject matter (health/disease terminology continuing correctly for
Hindi; political and economic-policy vocabulary staying on-topic for Nepali) — genuine evidence of
learned language structure, not just memorized n-grams, given these are held-out documents. Full
result sets (all 100 examples × 4 strategies, both languages) are in
`hindi/eval/generation_eval_hindi.json` and `nepali/eval/generation_eval_nepali.json`.

## 5. Attention Pattern Analysis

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

**Observations (Model L)**: the same qualitative mix appears — an attention-sink pattern on
position 0 in several heads (layer 0 head 1, layer 11 head 1 are the clearest, forming the same
broad triangular "mostly-first-token" shape as Model H), alongside heads with sharp, narrow spikes
on one specific earlier position that persist across many later query rows (layer 11 head 0 and
head 2). Per-head entropy ranges 1.57-2.50 nats (Hindi: 1.36-2.48) and mean attention distance
ranges 1.03-8.76 positions (Hindi: 0.18-9.61) — both models develop at least one strongly
local/positional head (mean distance ~1.0-1.1, essentially "attend to the immediately preceding
token") and at least one strongly diffuse head (entropy ~2.48-2.50, mean distance 7-8) at a similar
scale. Full per-head numbers: `nepali/eval/attention_analysis_nepali.json`.

**Learned vs. fixed positional encoding**: despite Model H using learned absolute embeddings and
Model L using fixed sinusoidal encoding, the two models converge to a **qualitatively similar**
attention repertoire — both develop a comparable mix of sharp local/positional heads, diffuse
content-integrating heads, and position-0 attention-sink heads, at similar entropy/distance
magnitudes, with no clean monotonic trend across depth in either model (entropy dips in the middle
layers and partially recovers by the last layer for both). This suggests that, at least at this
model scale and training budget, the *choice* of positional encoding scheme has less influence on
what attention patterns actually emerge than the training objective and data do — the network
finds broadly similar solutions to "how to use position information" whether that information is
injected as a learned table or a fixed function. This comparison is confounded by the two models
being trained on different languages/corpora (Section 6), so it isn't a fully isolated ablation of
positional encoding alone — a cleaner test would be training both schemes on the *same* language,
which is exactly what the assignment's optional bonus ablation (no positional embeddings at all)
would extend further.

## 6. Cross-Lingual Resource-Level Comparison

### 6.1 Reconciling the Perplexity Gap with Bits-per-Byte

Model H (Hindi) shows substantially lower test perplexity than Model L (Nepali) — **32.93 vs.
65.02** — despite identical architecture scale, training-token budget, and optimizer/schedule.
Taken at face value this looks like Model L is roughly twice as bad at language modeling. But
**bits-per-byte tells a different story: 0.5311 (H) vs. 0.5123 (L) — nearly identical, with Model L
marginally ahead** (Section 3). Since BPB measures bits needed per byte of the *original text*
rather than per token, and Model L's tokenizer packs more raw bytes into each token (11.76 vs. 9.49
bytes/token), a large share of the apparent perplexity gap is a tokenization-granularity artifact:
each Nepali token is individually a harder prediction problem, without the model actually being
worse at compressing/predicting the underlying text. The honest conclusion is that Model H and
Model L are much closer in genuine language-modeling ability than the headline perplexity numbers
suggest — the tokenizer choice, not just the corpus or the model, is doing a lot of the work in
that 2x figure.

### 6.2 Token and Document Composition Analysis

Given BPB reads roughly the same but perplexity doesn't, the more interesting question is *why*
Nepali tokens are individually harder to predict per-token. Two concrete, quantifiable candidates
from what's already known about the two corpora (Phase 1 report, `report/Report.md`):

1. **Document fragmentation.** Nepali documents average **52.2 words** each; Hindi documents
   average **174.1 words** — Hindi documents are **3.3x longer** on average
   (486,655,416 words / 2,796,018 docs vs. 495,136,094 words / 9,482,114 docs). This matters because
   training samples random 256-token windows from the *concatenated* token stream, not aligned to
   document boundaries: at ~1.4-1.5 tokens/word, an average Nepali document is only ~76 tokens, so a
   single 256-token training window statistically spans 3-4 separate Nepali documents, each
   transition being a "cold start" the model can't predict from local context. An average Hindi
   document (~244 tokens) mostly fills one window on its own. Nepali's training data is structurally
   full of far more of these hard-to-predict document-boundary transitions than Hindi's.
2. **Source composition.** ~94% of Nepali's 9.48M documents come from three large, automatically
   assembled bulk corpora (`sangraha`, `indiccorp`, `nepali_text_corpus`); Hindi's mix has a larger
   proportional share from curated sources (Wikipedia, Wikisource) and long-form content
   (`gigalekh`). Automated web-crawled text is typically noisier and less internally consistent than
   curated or long-form text.
3. **Tokenizer fertility** (1.4667 Nepali vs. 1.4067 Hindi) is a real but minor contributor — only
   ~4.3% relatively higher, far too small alone to explain the token-level gap.
4. **A genuine confound worth disclosing**: Model L's sinusoidal positional encoding (vs. Model H's
   learned absolute) was a deliberate architecture choice for comparison purposes (Section 1), but
   it means this H-vs-L result isn't perfectly controlled for architecture — some of the token-level
   gap could partly reflect that choice rather than purely the data/language difference.

### 6.3 Consistency of the Resource-Level Gap in Generation Quality

Not cleanly — which itself supports the Section 6.1 conclusion that the raw perplexity gap
overstates the real quality difference. chrF (the more informative of the n-gram metrics here,
Section 4.1) is actually very close between the two models and slightly **favors Nepali at
temp≥1.0** (19.73/19.87 vs. Hindi's 17.02/17.15), and Nepali's greedy repetition rate is lower than
Hindi's (32.7% vs. 48.0% — Section 4.2). The qualitative samples (4.3) show both models producing
comparably coherent, on-topic continuations at temp=1.0. So: on the metric BPB says should be
comparable (real generation/compression quality), the models score comparably; only the raw,
tokenizer-sensitive perplexity number makes Model L look substantially worse. This is a consistent
picture across intrinsic and generation-quality evaluation, not an isolated BPB artifact.

