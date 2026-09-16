# LMA Phase 3 — Reasoning Finetuning, Attention Analysis, and Final Report

This report consolidates the full project: Phase 1 (data/tokenizer), Phase 2 (pretraining/
evaluation), and Phase 3 (reasoning finetuning/attention comparison), for both **Hindi** (`hindi/`,
Model H) and **Nepali** (`nepali/`, Model L). No shared code, data, tokenizer, or weights between
the two languages at any stage of the project.

## Submission links

- **GitHub repository (branch `phase-3`):** https://github.com/CL3-410/individual-project-Zenith053/tree/phase-3
- **Kaggle pretraining notebook — Model H (Hindi):** https://www.kaggle.com/code/peeyushprashant/notebookb2f7ddb5ef
- **Kaggle pretraining notebook — Model L (Nepali):** https://www.kaggle.com/code/peeyushprashant/notebook02f7f43afe
- **Google Drive — pretrained checkpoints (Model H & Model L):** https://drive.google.com/drive/u/0/folders/1Bhsjh5UeeqFafXt25KyMT5bbckCPSVJx
- **Google Drive — Phase 1 datasets & tokenized corpora:** https://drive.google.com/drive/folders/1TMDi6dwRRbXGT1YDR4Edruh8nqgzgjJb?usp=drive_link
- **Google Drive — finetuned checkpoint, Model H (Hindi reasoning):** https://drive.google.com/drive/u/0/folders/1VRnYNlykod2Es4-JoMkS3w9TKvB9RQYr
- **Google Drive — finetuned checkpoint, Model L (Nepali reasoning):** https://drive.google.com/drive/u/0/folders/10H8kpVDFDS1hvd90h077DK-MLJEqORKS

## 1. Recap: Phase 1–2 in brief

Full detail in [`Report.md`](Report.md) (Phase 1) and [`Phase2_Report.md`](Phase2_Report.md) (Phase 2).
The headline numbers this report's analysis builds on:

| | Model H (Hindi) | Model L (Nepali) |
|---|---:|---:|
| Trainable parameters | 25,242,640 | 25,144,336 |
| Pretraining tokens | ~500M | ~500M |
| Positional embedding | Learned absolute | Sinusoidal (fixed) |
| Test perplexity (Phase 2) | 32.93 | 65.02 |
| Test bits-per-byte (Phase 2) | 0.5311 | 0.5123 |
| Avg. document length (source corpus) | 174.1 words | 52.2 words |
| Tokenizer fertility | 1.4067 | 1.4667 |

Phase 2's key finding: raw perplexity makes Model L look ~2x worse, but bits-per-byte (which
normalizes for tokenizer differences) shows the two models are much closer — Model L's gap is
mostly a tokenization-granularity artifact plus more fragmented source documents, not a
proportionally worse underlying language model.

## 2. Synthetic reasoning dataset (§3.1)

Built entirely programmatically — no downloaded benchmark used as the finetune set, per the
assignment's explicit constraint. Generators: [`hindi/reasoning/generate_reasoning_hindi.py`](../hindi/reasoning/generate_reasoning_hindi.py),
[`nepali/reasoning/generate_reasoning_nepali.py`](../nepali/reasoning/generate_reasoning_nepali.py) — independently
implemented (own name pools, own attribute/comparator vocabulary; Nepali is not a translation of
Hindi's templates).

### 2.1 Task types

Three closed-form-answer task types per language, matching both example styles the assignment
gives (numeric attribute comparison, and abstract `A > B, B > C` chains):

1. **Pairwise** — 2 entities, 1 numeric fact each (height/age/price/weight). *"राम की ऊँचाई 165 सेमी
   है और श्याम की ऊँचाई 178 सेमी है। कौन लंबा है?"* → `श्याम` (or `बराबर` on ties, ~10% of pairwise
   examples).
2. **Transitive superlative** — 3 entities, 2 chained *relational* facts (no raw numbers, mirroring
   the spec's literal `A > B, B > C` example): *"A, B से बड़ा है। B, C से बड़ा है। सबसे बड़ा कौन है?"*
3. **Transitive endpoint** — same chain, but asks about the two *non-adjacent* entities (A vs. C),
   which are never directly compared in the stated facts — forces chaining through B.

### 2.2 Anti-leakage design

- **Held-out entity names**: each of two name pools (person names for height/age; object names
  for price/weight) is split disjointly 70/15/15 — a name seen in train never appears in val or test.
- **Held-out comparator word**: each attribute has a primary comparator (used in train/val) and a
  synonym reserved for test only (e.g. height: `लंबा` train/val, `ऊँचा` test only).
- **Held-out sentence structure**: four structural renderings exist (S1–S4: combined-sentence,
  separate-sentence, a lexical/connector variant, and a fully reordered "question-first" form).
  S1–S3 are used throughout train/val/test; **S4 is never seen in train or val at all** — it's
  reserved for a dedicated `test_novel_structure` split (pairwise task only), specifically to test
  whether finetuning taught the underlying comparison *procedure* or just pattern-matched one
  sentence shape.
- Within every fact, which entity is mentioned first is randomized independent of its actual
  value/rank, so "pick whichever name comes first/last" is never a viable shortcut.

### 2.3 Dataset sizes (both languages, identical)

| Split | Count | Purpose |
|---|---:|---|
| train | 2,000 | finetuning |
| val | 300 | periodic eval during finetuning |
| test_seen | 400 | held-out names, structures S1–S3 (seen shapes) |
| test_novel_structure | 150 | held-out names, structure S4 only (never seen in training) |

(Originally generated at 6,000/800/1,000/200; downsized after review — this is a structurally
simple, closed-vocabulary task, and the earlier Alpaca-instruction-tuning exploration in this same
project had already shown most learnable signal on a task like this saturates within the first
~100 steps, so a much smaller set was judged sufficient and kept finetuning fast.)

### 2.4 Verification

Every label is computed directly from the actually-sampled values at generation time (never
hardcoded), but was still independently re-verified by **parsing the generated text itself** — a
separate script re-derives each example's ground truth from the literal Hindi/Nepali sentence and
cross-checks it against the stored answer, rather than trusting the generator's internal state.
This caught and led to fixing two real bugs before finetuning: (1) the attribute used for the
name-pool/comparator-word selection was being re-randomized independently inside the fact
renderer, causing prompts like "...का वज़न 91 किलो है... कौन लंबा है?" (weight fact, height
question); (2) a duplicated-word grammar bug where a heldout comparator that already meant
"more X" got a second "more" prepended by the superlative template. After both fixes: **0 errors**
across the full regenerated dataset (Hindi: 1,175+ transitive examples and all pairwise/S4 examples
independently re-verified; Nepali: same, with one initially-flagged case manually confirmed correct
— a checker artifact from Nepali's multi-word names, not a real bug).

## 3. Finetuning protocol (§3.1)

- **Starting point**: each language's own Phase 2 pretrained checkpoint (`{hindi,nepali}/train/checkpoints/checkpoint.pt`), weights only — fresh optimizer/LR schedule, since this is a new training phase.
- **Tokenizer/vocabulary**: unchanged from pretraining (`hindi_unigram_10000.model` / `nepali_unigram_10000.model`).
- **Loss masking**: `ignore_index=-100` added to both models' `forward()` (one-line, backward-compatible with pretraining) — the training loop masks every prompt token's target to `-100`, so the loss and gradient are computed only over the answer tokens (see [`hindi/reasoning/dataset_reasoning_hindi.py`](../hindi/reasoning/dataset_reasoning_hindi.py) / the Nepali equivalent).
- **Checkpoint format**: identical to pretraining — model weights, optimizer state, scheduler state, step, and config, atomically written. Own checkpoint/resume path (`--ckpt_dir`), separate from the pretrained starting point (`--pretrained_ckpt`).

| | Model H (Hindi) | Model L (Nepali) |
|---|---:|---:|
| Batch size | 32 | 32 |
| Peak / min learning rate | 3e-5 / 3e-6 | 3e-5 / 3e-6 |
| Warmup steps | 50 | 50 |
| **Steps actually used** | **1,200** | **100** |
| Wall-clock (GPU) | ~13.5 min | ~1.4 min |

![Hindi reasoning finetuning loss curve](figures/hindi_reasoning_loss_curve.png)
![Nepali reasoning finetuning loss curve](figures/nepali_reasoning_loss_curve.png)

(Nepali's plot is the final, retrained `--max_steps 100` run whose numbers are reported throughout
this section — the discarded 1,200-step overfitting run discussed just below was a separate,
earlier run not preserved in `reasoning_loss_history.json`.)

**Nepali required early stopping.** The originally planned 1,200 steps (identical to Hindi)
overfit badly: validation perplexity bottomed at **8.47 (step 50)** and then climbed steadily to
**29.19 by step 1,200** while train loss kept dropping (1.79 → 0.18) — a clean overfitting
signature, not just a plateau. The resulting checkpoint scored only **9.45% exact-match accuracy**,
with many predictions not even valid entity names (e.g. `चेत`, `लालम`, `हिता` — none of these exist
in the name pools). Retraining with `--max_steps 100` (matching where validation loss actually
bottomed, ppl 8.65) fixed this: accuracy rose to **21.5%**, and wrong predictions became
well-formed valid names again rather than corrupted fragments. Hindi's own validation loss stayed
in a healthy, non-monotonic 2.06–2.6 ppl band all the way through its full 1,200 steps — no
equivalent overfitting. Section 6 discusses why.

## 4. Results: pretrained vs. finetuned accuracy (§3.1)

Exact-match, greedy decoding (`{hindi,nepali}/reasoning/evaluate_reasoning_{hindi,nepali}.py`).

| | Model H (Hindi) | Model L (Nepali) |
|---|---:|---:|
| Pretrained (zero-shot) — overall | 0.0% | 0.0% |
| Finetuned — test_seen | **72.5%** (290/400) | **23.3%** (93/400) |
| Finetuned — test_novel_structure | **34.7%** (52/150) | **16.7%** (25/150) |
| Finetuned — overall | **62.2%** | **21.5%** |

Both models score **exactly 0%** zero-shot — the pretrained models have no concept of the
`उत्तर:`/`जवाफ:` answer cue at all; they either fall back into unrelated pretraining-domain
continuations (e.g. hallucinating "प्रताप, जो कि एक भारतीय राजनीतिज्ञ हैं..." — an invented
biography — in response to a comparison question) or degenerate into repeating the cue token.
Finetuning teaches the response format and the comparison behavior from nothing, which is exactly
what the large 0%→60%+ jump for Hindi demonstrates.

### 4.1 The "बराबर" (tie) bias — a genuine, quantified qualitative finding

| | Hindi test_seen | Hindi test_novel_structure | Nepali test_seen | Nepali test_novel_structure |
|---|---:|---:|---:|---:|
| True "बराबर" rate | 3.5% | 12.7% | 5.5% | 8.0% |
| **Predicted** "बराबर" rate | 17.2% | 36.0% | **0.0%** | **0.7%** |
| Accuracy, true-name cases | 73.6% | 36.6% | 24.6% | 18.1% |
| Accuracy, true-बराबर cases | 42.9% | 21.1% | 0.0% | 0.0% |

Two distinct, opposite failure modes, both traceable to how much stable training each model got:

- **Hindi (1,200 stable steps) over-predicts "बराबर"** — roughly 5x too often on test_seen (a
  distribution it was trained on), rising further under the unseen S4 structure. This is a
  calibration/hedging bias: with enough training to learn the task confidently, the model still
  falls back on "बराबर" as a low-risk default disproportionately often, and accuracy on genuine
  non-tie cases drops sharply on the never-seen sentence structure (73.6% → 36.6%) even though the
  model never once produces a malformed answer there — the *format* transferred perfectly, the
  *procedure* only partially.
- **Nepali (100 steps, necessarily short) never predicts "बराबर" at all** — 0% both splits, despite
  a true rate of 5.5–8.0%. It simply never had enough stable gradient steps to learn the rarer
  class before early stopping was required to avoid the overfitting collapse described in §3.

### 4.2 Qualitative examples

**Hindi, well-formed but wrong (test_novel_structure)**:
```
इनमें से कौन बड़ा है — दिव्या, जिसकी उम्र 65 वर्ष है, या अदिति, जिसकी उम्र 43 वर्ष है?
  true: दिव्या | predicted: बराबर
```
**Hindi, correct, chained reasoning (test_seen, transitive_endpoint)**:
```
वीरेन्द्र सूरज से लंबा है। सूरज विनीता से लंबा है। वीरेन्द्र और विनीता में से कौन लंबा है?
  true: वीरेन्द्र | predicted: वीरेन्द्र ✓
```
**Nepali, well-formed but wrong (test_seen)** — most errors after the early-stop fix pick a
plausible but incorrect valid name, e.g. predicting `संजय` for a comparison whose correct answer
was `सूरज`; a rare near-miss spelling hallucination was also observed (`सुरज` for `सूरज` — not a
name in any pool, a genuine minor generation error rather than an exact-match scoring artifact).

### 4.3 Follow-up: does more finetuning data help?

An additional experiment, run after the numbers above were finalized, to test a specific
hypothesis: was Nepali's overfitting at 1,200 steps (§3) a symptom of too little training data
(only 2,000 examples), such that more data would have let it survive the full 1,200-step budget
the way Hindi did? Both models were refinetuned from their **original Phase 2 pretrained
checkpoints** on a newly generated **5,000-example** train set (same generator, same task-type mix,
same anti-leakage design — just a larger `TARGET_COUNTS["train"]`), for the same 1,200-step budget
as Hindi's official run, then evaluated on that run's own held-out `test_seen`/`test_novel_structure`
splits.

![Reasoning finetuning accuracy: 2,000 vs. 5,000 training examples](figures/reasoning_data_scale_accuracy.png)
![Reasoning finetuning validation loss: 2,000 vs. 5,000 training examples](figures/reasoning_data_scale_loss_curves.png)

| | Hindi 2k (official) | Hindi 5k (follow-up) | Nepali 2k (official, 100 steps) | Nepali 5k (follow-up, 1,200 steps) |
|---|---:|---:|---:|---:|
| Overall accuracy | 62.2% | 62.6% | 21.5% | 8.0% |
| Val ppl: bottom → step-1200 | healthy, non-monotonic 2.06–2.6 band | healthy, non-monotonic band, ends 1.97 | 8.47 (step 50) → 29.19 | 9.49 (step 50) → **26.74** |

**Hindi: no change.** More data didn't move accuracy in either direction (62.2% → 62.6%, within
noise) — consistent with Hindi never having been data-starved or overfitting at 2,000 examples in
the first place.

**Nepali: more data did *not* fix the overfitting — the curve shape is nearly identical to the
official run, and it still bottoms out at step 50** (9.49 vs. 8.47 ppl) regardless of having 2.5x
more unique examples. Forced to run the same 1,200 steps as Hindi, Nepali's 5k run scores *worse*
(8.0%) than even the discarded, degenerate 2k/1,200-step run (9.45%, §3) — this rules out "not
enough data" as the cause of Nepali's instability. The actual fix remains what §3 already used:
**fewer steps** (early stopping around the step-50 minimum), not more examples. This points to the
answer space itself being the bottleneck — a small, low-entropy set of candidate answers (a
handful of entity names plus "बराबर") that the model can start overfitting to almost immediately,
independent of how many differently-worded prompts wrap around it.

**A direct confirmation of the §4.1 "बराबर" hypothesis.** §4.1 attributed Hindi's over-prediction
of "बराबर" and Nepali's complete non-prediction of it to *how many stable training steps* each
model got (1,200 vs. 100), not a language-specific difference. This follow-up tests that directly:
when Nepali is also run for the full 1,200 steps, it **does** start predicting "बराबर" — in fact
far more aggressively than Hindi (91.3% of `test_novel_structure` predictions are "बराबर" when the
true rate is only 8.7%, vs. Hindi's 50.7%/6.0% at the same step count). This is not the model
getting better at detecting ties — accuracy on genuine true-tie cases jumps to 76.9–92.3% purely
because the model is now guessing "बराबर" on the large majority of *all* examples, ties or not; it's
the same overfitting collapse responsible for the accuracy drop above, observed from a different
angle. It confirms the step-count explanation and rules out a tokenizer- or architecture-level
reason Nepali "can't" learn the tie concept.

Code/data for this follow-up (not part of the official Phase 3 deliverable, kept alongside it for
transparency): `{hindi,nepali}/reasoning/dataset_5k/`, `results_5k/`, `reasoning_loss_history_5k.json`,
and [`report/compare_reasoning_data_scale.py`](compare_reasoning_data_scale.py) (regenerates both
figures above).

## 5. Attention analysis, pretrained vs. finetuned (§3.2)

Reuses the Phase 2 attention toolkit (`CausalSelfAttention.last_attn`, entropy, mean attention
distance) run on both the pretrained and finetuned checkpoints over the same held-out reasoning
prompts. Scripts: [`hindi/reasoning/attention_compare_hindi.py`](../hindi/reasoning/attention_compare_hindi.py),
[`nepali/reasoning/attention_compare_nepali.py`](../nepali/reasoning/attention_compare_nepali.py).

![Hindi pretrained vs finetuned attention heatmaps](figures/hindi_reasoning_attention_heatmaps_compare.png)
![Hindi pretrained vs finetuned entropy/distance](figures/hindi_reasoning_attention_entropy_distance_compare.png)
![Nepali pretrained vs finetuned attention heatmaps](figures/nepali_reasoning_attention_heatmaps_compare.png)
![Nepali pretrained vs finetuned entropy/distance](figures/nepali_reasoning_attention_entropy_distance_compare.png)

**Early layer (layer 0)**: visually near-identical pretrained vs. finetuned, both languages — the
low-level local/positional attention pattern (attend mostly to nearby preceding tokens, plus an
attention-sink at position 0) is already well-formed from pretraining and finetuning doesn't need
to disturb it.

**Late layer (layer 11)**: this is where finetuning leaves a visible mark for Hindi — e.g. head 1
develops a clearer, repeated vertical-band attention to an early anchor token (likely a number or
comparator word) across many later query positions, consistent with the model learning to
repeatedly re-reference the key fact needed to answer. The entropy/distance summary plots confirm
this quantitatively but mildly: the overall shape of both curves (a dip through the middle layers,
a rise near the end) is preserved before and after finetuning — individual late-layer heads shift
by a few tenths of a nat, not a wholesale restructuring.

**Nepali shows visibly less change** pretrained vs. finetuned, at both layers. This lines up
directly with the training-duration finding in §3: only 100 finetuning steps (forced by the
overfitting issue) is roughly 12x fewer gradient updates than Hindi's 1,200, leaving much less
opportunity for attention patterns to drift from their pretrained state — the smaller behavioral
change (§4: 21.5% vs. 62.2% accuracy) and the smaller attention-level change are two views of the
same underlying cause.

**Which heads are local vs. content-based** (consistent with the Phase 2 finding on the pretrained
models, [`Phase2_Report.md`](Phase2_Report.md) §5): some heads (e.g. layer 0/11 head 0 in both
languages) show the attention-sink pattern — a learned key vector at position 0 that soaks up
probability mass whenever a head has nothing more specific to attend to, low mean distance for most
queries but a sharp spike back to position 0. Others (e.g. Hindi late-layer head 1 post-finetune)
show clear content-based, non-positional focus. Finetuning here amplifies existing content-based
heads slightly rather than creating new local/positional structure from scratch.

## 6. Final report 

### 6.1 How did data scale and quality differ between Model H and Model L?

Both received the same pretraining token budget (~500M) and identical reasoning-finetuning
dataset sizes (2,000/300/400/150), by design — the assignment requires comparable scale so
differences are attributable to language/data quality, not budget. Where they differ is corpus
*composition*: Hindi's source documents average 174.1 words vs. Nepali's 52.2 (a 3.3x gap,
[`Phase2_Report.md`](Phase2_Report.md) §6.2) — meaning Nepali pretraining saw far more
document-boundary-crossing context windows, a harder training signal per token. Tokenizer fertility
is close (1.4067 Hindi vs. 1.4667 Nepali) and only a minor contributor by comparison.

### 6.2 How do language-modeling and reasoning results compare across the two resource tiers?

The pattern **reverses direction** depending on which metric you look at. On raw intrinsic LM
perplexity, Hindi looks ~2x better (32.93 vs. 65.02); on bits-per-byte, the two are nearly
identical (0.5311 vs. 0.5123) — Phase 2's central finding that perplexity overstates the gap. On
reasoning finetuning, the gap is real and does **not** shrink under a fairer lens: 62.2% vs. 21.5%
overall exact-match, using literally the same architecture, hyperparameter template, and
dataset size for both languages. The mechanism is different, though: it isn't that Nepali's
finetuning produced weaker generalization on equal footing — Nepali's finetuning run was cut to
1/12th of Hindi's step count specifically because more training caused it to overfit. So the
resourcing gap didn't just make the Nepali reasoning result *worse*, it made *stable finetuning
itself* harder to achieve at all.

### 6.3 What tokenizer/corpus factors most affected the lower-resource model?

Two connected factors, both established in Phase 2 and both plausibly implicated in Phase 3's
overfitting result:

1. **Document fragmentation** (52.2 vs. 174.1 words/doc) means Nepali's pretrained representations
   were built from more fragmented, `eos`-crossing context — a less consistent training signal
   per token than Hindi's longer documents. A base model whose representations are less crisply
   formed to begin with has less to "fall back on" when a small finetuning set starts pulling it
   toward memorizing specific training examples, which is consistent with Nepali's finetuning loss
   overfitting far faster (val ppl climbing after only ~50 steps) than Hindi's.
2. **Tokenizer fertility** (1.4667 vs. 1.4067) is small but compounds the same direction — a
   slightly less efficient tokenization means slightly more tokens per unit of real content,
   diluting the effective amount of "real" signal in a fixed-size finetuning set.

Neither factor is really about the *reasoning task's vocabulary* (both languages' comparator/name
vocabularies are equally simple by construction) — they're about the *quality of the starting
point* the pretrained model provided, which the reasoning-finetuning stage inherited directly.

### 6.4 What evidence explains the observed differences?

Three independent pieces of evidence all point the same direction, not just one number in
isolation:

- **The loss curves**: Nepali's validation perplexity has a clean, monotonic overfitting shape
  (8.47 → 29.19 while train loss keeps dropping); Hindi's oscillates in a stable 2.06–2.6 band for
  the same relative training duration. This is a training-dynamics difference, observable before
  any accuracy number is even computed.
- **The accuracy numbers**: even after fixing Nepali's overfitting via early stopping, its ceiling
  (21.5%) is far below Hindi's (62.2%) — so this isn't purely a "stopped too early" artifact; less
  stable training genuinely bought it less.
- **The failure-mode qualitative difference**: Hindi's errors are calibration mistakes (an
  over-confident "बराबर" bias) on top of otherwise well-formed output; Nepali's overfitted
  checkpoint produced actual malformed non-name text, and even its fixed, early-stopped checkpoint
  never learned the rarer "बराबर" class at all (0% on true-tie cases both splits) — evidence of a
  model that simply ran out of stable training time before reaching the same competence tier
  Hindi's model reached, not one that converged to a different but equally competent policy.

All three trace back to the same root cause already established in Phase 2: Nepali's pretraining
corpus (shorter documents, marginally worse tokenizer fertility) produced a base model with less
robust representations, and that weakness surfaced downstream as reduced tolerance for
finetuning — a concrete, evidenced link between a Phase 1/2 data property and a Phase 3 training
outcome, not just two separately-worse numbers.

## 7. Attention toolkit reuse note

Per §3.2's instruction to "reuse the Phase 2 attention toolkit," `attention_compare_{hindi,nepali}.py`
is built directly from `hindi/eval/attention_analysis_hindi.py` / `nepali/eval/attention_analysis_nepali.py`'s
approach (same `collect_attn`/`entropy_and_distance`/heatmap-plotting functions), extended to load
two checkpoints and plot them side by side rather than one.

