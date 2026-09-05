"""
Ad-hoc prompting for the Nepali monolingual LM (Model L) -- give it your own
text and see what it generates. For scored evaluation against held-out data,
see generate_nepali.py instead; this script is just for trying things out.
Independent of hindi/eval/prompt_hindi.py: no shared code.

Run (from repo root, with the project venv):
    myenv/bin/python nepali/eval/prompt_nepali.py --prompt "आज मौसम धेरै"
    myenv/bin/python nepali/eval/prompt_nepali.py --prompt "आज मौसम धेरै" --temperature 0.8 --max_new_tokens 80

Omit --prompt to enter an interactive loop (one prompt per line, empty line to quit).
"""

import argparse
import os
import sys

import sentencepiece as spm
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(SCRIPT_DIR, "..", "model"))  # sibling dir; not a package
from transformer_nepali import NepaliTransformer, NepaliTransformerConfig  # noqa: E402

DEFAULT_MODEL_CONFIG = os.path.join(SCRIPT_DIR, "..", "configs", "nepali_model_config.json")
DEFAULT_CHECKPOINT = os.path.join(SCRIPT_DIR, "..", "train", "checkpoints", "checkpoint.pt")
DEFAULT_TOKENIZER = os.path.join(SCRIPT_DIR, "..", "tokenizer", "nepali_unigram_10000.model")
EOS_ID = 2


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_config", default=DEFAULT_MODEL_CONFIG)
    ap.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    ap.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    ap.add_argument("--prompt", default=None, help="text to continue; omit for interactive mode")
    ap.add_argument("--max_new_tokens", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=None, help="omit for greedy decoding")
    ap.add_argument("--device", default=None)
    return ap.parse_args()


def load_model(model_config_path: str, checkpoint_path: str, device: str):
    config = NepaliTransformerConfig.from_json(model_config_path)
    model = NepaliTransformer(config).to(device)
    payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model, config


@torch.no_grad()
def generate(model, prefix_ids: list, max_new_tokens: int, device: str, block_size: int, temperature: float = None):
    # temperature=None means greedy (argmax); otherwise multinomial sampling from the temperature-scaled distribution
    ids = list(prefix_ids)
    for _ in range(max_new_tokens):
        context = ids[-block_size:]  # crop to the model's context window if generation has grown past it
        x = torch.tensor([context], dtype=torch.long, device=device)
        logits, _ = model(x)
        last_logits = logits[0, -1, :]
        if temperature is None:
            next_id = torch.argmax(last_logits).item()
        else:
            probs = torch.softmax(last_logits / temperature, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1).item()
        if next_id == EOS_ID:
            break
        ids.append(next_id)
    return ids[len(prefix_ids):]


def run_prompt(model, config, sp, prompt: str, max_new_tokens: int, temperature: float, device: str):
    prefix_ids = sp.encode(prompt, out_type=int)
    if len(prefix_ids) >= config.block_size:
        prefix_ids = prefix_ids[-(config.block_size - max_new_tokens):]  # keep room for generation within the context window
    generated_ids = generate(model, prefix_ids, max_new_tokens, device, config.block_size, temperature)
    continuation = sp.decode(generated_ids)
    print(f"\n{prompt}\033[92m{continuation}\033[0m\n")  # green ANSI so the generated part is visually distinct from the prompt


def main():
    args = parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    sp = spm.SentencePieceProcessor(model_file=args.tokenizer)
    model, config = load_model(args.model_config, args.checkpoint, device)
    mode = "greedy" if args.temperature is None else f"temperature={args.temperature}"
    print(f"loaded checkpoint {args.checkpoint} on {device} ({mode})")

    if args.prompt is not None:
        run_prompt(model, config, sp, args.prompt, args.max_new_tokens, args.temperature, device)
        return

    print("Interactive mode -- type a Nepali prompt and press enter (empty line to quit).")
    while True:
        try:
            prompt = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not prompt:
            break
        run_prompt(model, config, sp, prompt, args.max_new_tokens, args.temperature, device)


if __name__ == "__main__":
    main()
