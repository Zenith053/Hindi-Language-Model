"""
Generation-quality evaluation for the Nepali monolingual LM (Model L).

Samples prefixes from held-out TEST documents, generates continuations under
greedy decoding and temperature sampling (0.5, 1.0, 1.5), and scores them
against the documents' actual continuations with BLEU, chrF, and ROUGE-L,
plus repetition-rate and Distinct-1/2 diversity diagnostics. Independent of
hindi/eval/generate_hindi.py: no shared code.

Run (from repo root, with the project venv):
    myenv/bin/python nepali/eval/generate_nepali.py \\
        --checkpoint nepali/train/checkpoints/checkpoint.pt
"""

import argparse
import json
import os
import random
import re
import sys

import sacrebleu
import sentencepiece as spm
import torch
from rouge_score import rouge_scorer

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(SCRIPT_DIR, "..", "model"))  # sibling dir; not a package
from transformer_nepali import NepaliTransformer, NepaliTransformerConfig  # noqa: E402

DEFAULT_MODEL_CONFIG = os.path.join(SCRIPT_DIR, "..", "configs", "nepali_model_config.json")
DEFAULT_CHECKPOINT = os.path.join(SCRIPT_DIR, "..", "train", "checkpoints", "checkpoint.pt")
DEFAULT_TOKENIZER = os.path.join(SCRIPT_DIR, "..", "tokenizer", "nepali_unigram_10000.model")
DEFAULT_TEST_JSONL = os.path.join(SCRIPT_DIR, "..", "dataset", "splits", "test.jsonl")
DEFAULT_OUT = os.path.join(SCRIPT_DIR, "generation_eval_nepali.json")
TEXT_RE = re.compile(r'"text":\s*"(.*)"\}\s*$')  # regex fallback for kantipur_epaper.jsonl's occasional malformed JSON lines
EOS_ID = 2

PREFIX_LEN = 64  # tokens of context given to the model
CONTINUATION_LEN = 64  # tokens generated / compared against the true continuation
N_SAMPLES = 100
SEED = 0


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_config", default=DEFAULT_MODEL_CONFIG)
    ap.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    ap.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    ap.add_argument("--test_jsonl", default=DEFAULT_TEST_JSONL)
    ap.add_argument("--n_samples", type=int, default=N_SAMPLES)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=DEFAULT_OUT)
    return ap.parse_args()


def load_model(model_config_path: str, checkpoint_path: str, device: str):
    config = NepaliTransformerConfig.from_json(model_config_path)
    model = NepaliTransformer(config).to(device)
    payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model, config


def build_eval_examples(test_jsonl_path: str, sp: spm.SentencePieceProcessor, n_samples: int, min_len: int):
    """Sample n_samples held-out docs long enough to slice into (prefix, reference continuation)."""
    candidates = []
    with open(test_jsonl_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:  # try/except: fall back to regex when a line fails strict JSON parsing
                text = json.loads(line)["text"]
            except json.JSONDecodeError:
                m = TEXT_RE.search(line)
                if not m:
                    continue
                text = m.group(1)
            ids = sp.encode(text, out_type=int)
            if len(ids) >= min_len:
                candidates.append(ids)

    random.seed(SEED)  # reproducible sample selection -- same held-out examples every run
    random.shuffle(candidates)
    chosen = candidates[:n_samples]
    return [
        {"prefix_ids": ids[:PREFIX_LEN], "reference_ids": ids[PREFIX_LEN : PREFIX_LEN + CONTINUATION_LEN]}
        for ids in chosen
    ]


@torch.no_grad()
def generate(model, prefix_ids: list, max_new_tokens: int, device: str, block_size: int, temperature: float = None):
    # temperature=None means greedy (argmax); otherwise multinomial sampling from the temperature-scaled distribution
    ids = list(prefix_ids)
    for _ in range(max_new_tokens):
        context = ids[-block_size:]  # crop to the model's context window if generation has grown past it
        x = torch.tensor([context], dtype=torch.long, device=device)
        logits, _ = model(x)
        last_logits = logits[0, -1, :]  # (vocab_size,) -- only the next-token distribution at the final position is needed
        if temperature is None:
            next_id = torch.argmax(last_logits).item()
        else:
            probs = torch.softmax(last_logits / temperature, dim=-1)  # higher temperature -> flatter distribution -> more random
            next_id = torch.multinomial(probs, num_samples=1).item()
        if next_id == EOS_ID:
            break
        ids.append(next_id)
    return ids[len(prefix_ids):]  # only the newly generated continuation, not the prefix


def repetition_rate(token_ids: list, n: int = 3) -> float:
    """Fraction of n-grams in a single generation that are repeats of an earlier n-gram in the same generation."""
    if len(token_ids) < n:
        return 0.0
    ngrams = [tuple(token_ids[i : i + n]) for i in range(len(token_ids) - n + 1)]
    seen = set()
    repeated = 0
    for ng in ngrams:
        if ng in seen:
            repeated += 1
        seen.add(ng)
    return repeated / len(ngrams)


def distinct_n(all_token_lists: list, n: int) -> float:
    """Distinct-N: unique n-grams / total n-grams, pooled across every generation for one decoding strategy
    (a corpus-level diversity measure, not averaged per-sample)."""
    total, unique = 0, set()
    for ids in all_token_lists:
        for i in range(len(ids) - n + 1):
            unique.add(tuple(ids[i : i + n]))
            total += 1
    return len(unique) / total if total > 0 else 0.0


def score_strategy(sp, generations: list, references: list) -> dict:
    hyp_texts = [sp.decode(ids) for ids in generations]
    ref_texts = [sp.decode(ids) for ids in references]

    bleu = sacrebleu.corpus_bleu(hyp_texts, [ref_texts])  # [ref_texts]: sacrebleu expects one list per reference set
    chrf = sacrebleu.corpus_chrf(hyp_texts, [ref_texts])

    rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)  # no stemmer -- stemming is English-specific, meaningless for Devanagari
    rouge_l_scores = [rouge.score(ref, hyp)["rougeL"].fmeasure for ref, hyp in zip(ref_texts, hyp_texts)]
    rouge_l = sum(rouge_l_scores) / len(rouge_l_scores)

    rep_rates = [repetition_rate(ids) for ids in generations]
    avg_repetition_rate = sum(rep_rates) / len(rep_rates)

    return {
        "bleu": round(bleu.score, 3),
        "chrf": round(chrf.score, 3),
        "rouge_l_f1": round(rouge_l, 4),
        "repetition_rate": round(avg_repetition_rate, 4),
        "distinct_1": round(distinct_n(generations, 1), 4),
        "distinct_2": round(distinct_n(generations, 2), 4),
        "avg_generated_length": round(sum(len(g) for g in generations) / len(generations), 2),
    }


def main():
    args = parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    sp = spm.SentencePieceProcessor(model_file=args.tokenizer)
    model, config = load_model(args.model_config, args.checkpoint, device)
    print(f"loaded checkpoint {args.checkpoint} on {device}")

    examples = build_eval_examples(args.test_jsonl, sp, args.n_samples, min_len=PREFIX_LEN + CONTINUATION_LEN)
    print(f"built {len(examples)} held-out (prefix, reference) pairs")

    references = [ex["reference_ids"] for ex in examples]
    strategies = {"greedy": None, "temp_0.5": 0.5, "temp_1.0": 1.0, "temp_1.5": 1.5}

    results = {"language": "nepali", "checkpoint": os.path.abspath(args.checkpoint), "n_samples": len(examples), "strategies": {}}
    qualitative_samples = []

    for name, temperature in strategies.items():
        generations = [generate(model, ex["prefix_ids"], CONTINUATION_LEN, device, config.block_size, temperature) for ex in examples]
        results["strategies"][name] = score_strategy(sp, generations, references)
        print(f"[{name}] {results['strategies'][name]}")

        if name in ("greedy", "temp_1.0"):  # keep a few qualitative examples for the report, not every strategy
            for i in range(min(3, len(examples))):
                qualitative_samples.append({
                    "strategy": name,
                    "prefix": sp.decode(examples[i]["prefix_ids"]),
                    "reference": sp.decode(references[i]),
                    "generated": sp.decode(generations[i]),
                })

    results["qualitative_samples"] = qualitative_samples
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
