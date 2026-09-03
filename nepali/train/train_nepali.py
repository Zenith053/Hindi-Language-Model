"""
Pretraining loop for the Nepali monolingual LM (Model L): AdamW + warmup/cosine
LR schedule, gradient clipping, mixed precision, periodic validation, and
Kaggle-aware checkpointing (step-based atomic saves; optional push of the
checkpoint directory as a new Kaggle Dataset version via the `kaggle` API,
for persistence across Kaggle's ~9-12h session cap). Independent of
hindi/train/train_hindi.py: no shared code.

Designed to run unmodified both locally (CPU/small GPU, for smoke-testing
with --max_steps/--eval_interval/--checkpoint_interval overrides on a tiny
run) and on Kaggle (--ckpt_dir /kaggle/working/checkpoints, --resume_from
pointing at a read-only /kaggle/input/... mount from a prior session,
--push_to_kaggle with --kaggle_dataset).

Run (local smoke test, a handful of steps):
    myenv/bin/python nepali/train/train_nepali.py \\
        --max_steps 20 --eval_interval 10 --checkpoint_interval 10 --batch_size 4 --device cpu

Run (Kaggle, full run):
    python nepali/train/train_nepali.py \\
        --ckpt_dir /kaggle/working/checkpoints \\
        --resume_from /kaggle/input/nepali-model-l-checkpoints/checkpoint.pt \\
        --push_to_kaggle --kaggle_dataset <username>/nepali-model-l-checkpoints
"""

import argparse
import dataclasses
import json
import logging
import math
import os
import sys
import time

import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(SCRIPT_DIR, "..", "model"))  # sibling dir; not a package, so path insertion is needed to import it
from transformer_nepali import NepaliTransformer, NepaliTransformerConfig  # noqa: E402 -- import after sys.path setup, required here

from dataset_nepali import load_nepali_datasets  # same directory as this script, no path insertion needed

DEFAULT_MODEL_CONFIG = os.path.join(SCRIPT_DIR, "..", "configs", "nepali_model_config.json")
DEFAULT_TRAIN_CONFIG = os.path.join(SCRIPT_DIR, "..", "configs", "nepali_train_config.json")
DEFAULT_CKPT_DIR = os.path.join(SCRIPT_DIR, "checkpoints")
DEFAULT_LOG_DIR = os.path.join(SCRIPT_DIR, "..", "logs")
# ^ these SCRIPT_DIR-relative defaults assume this script lives in a writable checkout (true
# locally). On Kaggle, this script is read from a read-only /kaggle/input/... Dataset mount, so
# --log_dir/--loss_history/--ckpt_dir must be pointed at /kaggle/working/... instead -- see main().


def setup_logging(log_dir: str) -> logging.Logger:
    os.makedirs(log_dir, exist_ok=True)
    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    file_handler = logging.FileHandler(os.path.join(log_dir, "train_nepali.log"), encoding="utf-8")
    file_handler.setFormatter(formatter)
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.handlers.clear()  # avoid duplicate handlers if this module is re-imported (e.g. in a notebook)
    root.addHandler(file_handler)
    root.addHandler(console_handler)
    return logging.getLogger("train_nepali")


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_config", default=DEFAULT_MODEL_CONFIG)
    ap.add_argument("--train_config", default=DEFAULT_TRAIN_CONFIG)
    ap.add_argument("--data_dir", default=None, help="dir holding the tokenized manifests (e.g. /kaggle/input/lma-nepali-data); defaults to this repo's local nepali/dataset/tokenized/")
    ap.add_argument("--ckpt_dir", default=DEFAULT_CKPT_DIR, help="writable dir for this session's checkpoints")
    ap.add_argument("--log_dir", default=DEFAULT_LOG_DIR, help="writable dir for the log file (e.g. /kaggle/working/logs)")
    ap.add_argument("--loss_history", default=None, help="writable path for loss_history.json; defaults to alongside --ckpt_dir's parent")
    ap.add_argument("--resume_from", default=None, help="fallback read-only checkpoint (e.g. a mounted Kaggle Dataset) used only if --ckpt_dir has none yet")
    ap.add_argument("--push_to_kaggle", action="store_true", help="push --ckpt_dir as a new Kaggle Dataset version after each checkpoint save")
    ap.add_argument("--kaggle_dataset", default=None, help="'<username>/<slug>' of the Kaggle Dataset to push checkpoints to")
    ap.add_argument("--device", default=None, help="override train config's device (cuda/cpu); auto-detects if omitted")
    # smoke-test overrides -- take precedence over the JSON train config when passed
    ap.add_argument("--max_steps", type=int, default=None)
    ap.add_argument("--eval_interval", type=int, default=None)
    ap.add_argument("--checkpoint_interval", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=None)
    return ap.parse_args()


def get_lr_lambda(warmup_steps: int, max_steps: int, peak_lr: float, min_lr: float):
    """Returns a function step -> multiplier on the optimizer's base (peak) LR, for torch's LambdaLR.
    Linear warmup for the first warmup_steps, then cosine decay from peak_lr down to min_lr."""
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps  # linear ramp 0 -> 1 over the warmup window
        if step > max_steps:
            return min_lr / peak_lr  # clamp at the floor past the schedule's end
        decay_ratio = (step - warmup_steps) / max(1, max_steps - warmup_steps)
        coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))  # 1 -> 0 as decay_ratio goes 0 -> 1
        return (min_lr + coeff * (peak_lr - min_lr)) / peak_lr
    return lr_lambda


def save_checkpoint(path_dir, model, optimizer, scheduler, scaler, step, model_config):
    os.makedirs(path_dir, exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "step": step,
        "model_config": dataclasses.asdict(model_config),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    final_path = os.path.join(path_dir, "checkpoint.pt")
    tmp_path = final_path + ".tmp"
    torch.save(payload, tmp_path)
    os.replace(tmp_path, final_path)  # atomic on POSIX: a reader never observes a half-written file, and a kill mid-save leaves the old checkpoint intact
    return final_path


def load_checkpoint(path, model, optimizer, scheduler, scaler, device):
    payload = torch.load(path, map_location=device)
    model.load_state_dict(payload["model_state_dict"])
    optimizer.load_state_dict(payload["optimizer_state_dict"])
    scheduler.load_state_dict(payload["scheduler_state_dict"])
    if "scaler_state_dict" in payload:
        scaler.load_state_dict(payload["scaler_state_dict"])
    torch.set_rng_state(payload["torch_rng_state"].cpu())  # tensor must be a CPU byte tensor regardless of training device
    if payload.get("cuda_rng_state_all") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(payload["cuda_rng_state_all"])
    return payload["step"]


def push_checkpoint_to_kaggle(ckpt_dir: str, kaggle_dataset: str, step: int, log: logging.Logger):
    # imported lazily: the `kaggle` package/CLI is only needed when actually pushing, so local
    # smoke tests (where it's likely not installed) never hit this import
    import subprocess
    try:
        result = subprocess.run(
            ["kaggle", "datasets", "version", "-p", ckpt_dir, "-m", f"checkpoint at step {step}"],
            capture_output=True, text=True, timeout=600,
        )
        if result.returncode != 0:
            log.warning(f"kaggle datasets version failed (continuing training regardless): {result.stderr.strip()}")
        else:
            log.info(f"pushed checkpoint at step {step} to Kaggle dataset {kaggle_dataset}")
    except (FileNotFoundError, subprocess.TimeoutExpired) as e:
        log.warning(f"kaggle CLI unavailable, skipping push (continuing training regardless): {e}")


@torch.no_grad()
def estimate_val_loss(model, val_ds, eval_iters, batch_size, device, device_type, amp_dtype):
    model.eval()
    losses = torch.zeros(eval_iters)
    for i in range(eval_iters):
        x, y = val_ds.get_batch(batch_size, device)
        with torch.autocast(device_type=device_type, dtype=amp_dtype, enabled=(device_type == "cuda")):
            _, loss = model(x, y)
        losses[i] = loss.item()
    model.train()
    return losses.mean().item()


def append_loss_history(entry: dict, loss_history_path: str):
    history = []
    if os.path.exists(loss_history_path):
        with open(loss_history_path, encoding="utf-8") as f:
            history = json.load(f)
    history.append(entry)
    with open(loss_history_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)  # rewritten in full each time -- history stays only tens-to-hundreds of entries, negligible cost


def main():
    args = parse_args()
    log = setup_logging(args.log_dir)
    # default loss_history.json next to --ckpt_dir rather than SCRIPT_DIR -- ckpt_dir is always
    # writable (either the local default or a Kaggle-provided /kaggle/working/... path), whereas
    # SCRIPT_DIR is read-only when this script runs from a mounted Kaggle Dataset
    loss_history_path = args.loss_history or os.path.join(os.path.dirname(args.ckpt_dir), "loss_history.json")

    model_config = NepaliTransformerConfig.from_json(args.model_config)
    with open(args.train_config, encoding="utf-8") as f:
        train_config = json.load(f)

    # CLI overrides win over the JSON train config, for quick local smoke-testing without editing the file
    batch_size = args.batch_size or train_config["batch_size"]
    max_steps = args.max_steps or train_config["max_steps"]
    eval_interval = args.eval_interval or train_config["eval_interval"]
    checkpoint_interval = args.checkpoint_interval or train_config["checkpoint_interval"]
    grad_accum_steps = train_config["grad_accum_steps"]
    log_interval = train_config["log_interval"]
    eval_iters = train_config["eval_iters"]

    device = args.device or train_config["device"]
    if device.startswith("cuda") and not torch.cuda.is_available():
        log.warning("cuda requested but not available, falling back to cpu")
        device = "cpu"
    device_type = "cuda" if device.startswith("cuda") else "cpu"
    amp_dtype = torch.float16  # AMP only actually engages when device_type == "cuda" (see autocast(enabled=...) calls below)

    log.info(f"device={device} model_config={model_config}")

    model = NepaliTransformer(model_config).to(device)
    log.info(f"model params: {model.get_num_params():,}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_config["learning_rate"],
        weight_decay=train_config["weight_decay"],
        betas=(0.9, 0.95),  # GPT-2/nanoGPT-style beta2 (0.95 instead of Adam's default 0.999) -- reacts faster to recent gradients
    )
    lr_lambda = get_lr_lambda(train_config["warmup_steps"], max_steps, train_config["learning_rate"], train_config["min_lr"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler(device_type, enabled=(device_type == "cuda"))  # no-op on CPU; scales the loss to avoid FP16 gradient underflow on CUDA

    train_ds, val_ds = load_nepali_datasets(model_config.block_size, data_dir=args.data_dir)

    start_step = 0
    local_ckpt = os.path.join(args.ckpt_dir, "checkpoint.pt")
    if os.path.exists(local_ckpt):
        start_step = load_checkpoint(local_ckpt, model, optimizer, scheduler, scaler, device)
        log.info(f"resumed from {local_ckpt} at step {start_step}")
    elif args.resume_from and os.path.exists(args.resume_from):
        start_step = load_checkpoint(args.resume_from, model, optimizer, scheduler, scaler, device)
        log.info(f"resumed from {args.resume_from} at step {start_step}")
    else:
        log.info("no checkpoint found, starting from scratch")

    model.train()
    t_start = time.time()
    for step in range(start_step, max_steps):
        optimizer.zero_grad(set_to_none=True)  # set_to_none avoids allocating/zeroing gradient tensors -- a cheap speedup over zero_grad()

        micro_losses = []
        for _ in range(grad_accum_steps):
            x, y = train_ds.get_batch(batch_size, device)
            with torch.autocast(device_type=device_type, dtype=amp_dtype, enabled=(device_type == "cuda")):
                _, loss = model(x, y)
                loss = loss / grad_accum_steps  # normalize so accumulated gradients match a single batch of size batch_size*grad_accum_steps
            scaler.scale(loss).backward()  # scales the loss up before backward so small FP16 gradients don't flush to zero
            micro_losses.append(loss.item() * grad_accum_steps)

        scaler.unscale_(optimizer)  # undo the scaling before clipping, so the clip threshold applies to true gradient magnitudes
        torch.nn.utils.clip_grad_norm_(model.parameters(), train_config["grad_clip"])
        scaler.step(optimizer)  # skips the step entirely if any gradient is inf/nan (can happen early in FP16 training)
        scaler.update()
        scheduler.step()

        if (step + 1) % log_interval == 0:
            elapsed = time.time() - t_start
            tokens_seen = (step + 1) * batch_size * grad_accum_steps * model_config.block_size
            current_lr = scheduler.get_last_lr()[0]
            log.info(f"step {step + 1}/{max_steps} loss={sum(micro_losses) / len(micro_losses):.4f} "
                      f"lr={current_lr:.2e} tokens_seen={tokens_seen:,} elapsed={elapsed:.1f}s")

        if (step + 1) % eval_interval == 0 or (step + 1) == max_steps:
            val_loss = estimate_val_loss(model, val_ds, eval_iters, batch_size, device, device_type, amp_dtype)
            tokens_seen = (step + 1) * batch_size * grad_accum_steps * model_config.block_size
            log.info(f"step {step + 1} val_loss={val_loss:.4f} val_ppl={math.exp(val_loss):.2f}")
            append_loss_history({
                "step": step + 1,
                "train_loss": sum(micro_losses) / len(micro_losses),
                "val_loss": val_loss,
                "val_ppl": math.exp(val_loss),
                "lr": scheduler.get_last_lr()[0],
                "tokens_seen": tokens_seen,
            }, loss_history_path)

        if (step + 1) % checkpoint_interval == 0 or (step + 1) == max_steps:
            ckpt_path = save_checkpoint(args.ckpt_dir, model, optimizer, scheduler, scaler, step + 1, model_config)
            log.info(f"saved checkpoint: {ckpt_path}")
            if args.push_to_kaggle:
                push_checkpoint_to_kaggle(args.ckpt_dir, args.kaggle_dataset, step + 1, log)

    log.info("training complete")


if __name__ == "__main__":
    main()
