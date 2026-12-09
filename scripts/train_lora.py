"""Fine-tune the open-weight model on the desk's labeled headlines with LoRA.

LoRA (low-rank adaptation) freezes the base model and trains small add-on
matrices, so the "owned" part of the model is a file of a few dozen megabytes
that lives next to the base model and can be re-trained whenever analysts add
corrections. Loss is computed only on the answer word, not on the prompt.

Examples:
  python scripts/train_lora.py                      # full run (GPU recommended)
  python scripts/train_lora.py --limit 200 --epochs 1   # quick smoke test
  python scripts/train_lora.py --extra-file data/feedback.jsonl   # add analyst corrections
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app.model import label_first_tokens, pick_device, score_conversations  # noqa: E402
from app.prompts import LABELS, classify_messages  # noqa: E402


def load_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def balance(rows: list[dict], floor: float, seed: int) -> list[dict]:
    """Oversample minority labels up to `floor` x the majority count."""
    rng = random.Random(seed)
    counts = Counter(r["label"] for r in rows)
    target = int(max(counts.values()) * floor)
    out = list(rows)
    for label, n in counts.items():
        if n < target:
            pool = [r for r in rows if r["label"] == label]
            out += [rng.choice(pool) for _ in range(target - n)]
    rng.shuffle(out)
    return out


def encode(tokenizer, row: dict, max_length: int) -> dict:
    """Token ids for prompt + answer; labels are -100 on the prompt so only the answer is learned."""
    messages = classify_messages(row["text"])
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    full = tokenizer.apply_chat_template(messages + [{"role": "assistant", "content": row["label"]}], tokenize=False)
    prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids
    full_ids = tokenizer(full, add_special_tokens=False).input_ids
    if full_ids[:len(prompt_ids)] != prompt_ids:  # template quirk: build the answer by hand
        answer = tokenizer(row["label"], add_special_tokens=False).input_ids + [tokenizer.eos_token_id]
        full_ids = prompt_ids + answer
    if len(full_ids) > max_length:  # keep the end (headline + answer)
        cut = len(full_ids) - max_length
        full_ids, prompt_ids = full_ids[cut:], prompt_ids[cut:]
    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
    return {"input_ids": full_ids, "labels": labels}


def collate(batch: list[dict], pad_id: int) -> dict:
    width = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), width), -100, dtype=torch.long)
    mask = torch.zeros((len(batch), width), dtype=torch.long)
    for i, b in enumerate(batch):
        n = len(b["input_ids"])
        ids[i, :n] = torch.tensor(b["input_ids"])
        labels[i, :n] = torch.tensor(b["labels"])
        mask[i, :n] = 1
    return {"input_ids": ids, "labels": labels, "attention_mask": mask}


def dev_accuracy(model, tokenizer, rows: list[dict], device: str, label_ids) -> float:
    model.eval()
    tokenizer.padding_side = "left"
    probs = score_conversations(model, tokenizer, [classify_messages(r["text"]) for r in rows], device, label_ids, batch_size=16)
    tokenizer.padding_side = "right"
    model.train()
    hits = sum(max(p, key=p.get) == r["label"] for p, r in zip(probs, rows))
    return hits / max(1, len(rows))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--train-file", default=str(ROOT / "data" / "processed" / "train.jsonl"))
    ap.add_argument("--dev-file", default=str(ROOT / "data" / "processed" / "dev.jsonl"))
    ap.add_argument("--extra-file", action="append", default=[], help="more labeled rows, e.g. analyst corrections")
    ap.add_argument("--output-dir", default=str(ROOT / "adapters" / "ownalpha-lora"))
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--max-length", type=int, default=192)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--balance-floor", type=float, default=0.5, help="0 disables oversampling")
    ap.add_argument("--dev-limit", type=int, default=400)
    ap.add_argument("--limit", type=int, default=0, help="train on the first N rows only (smoke tests)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = pick_device(args.device)

    rows = load_jsonl(args.train_file)
    for extra in args.extra_file:
        extra_rows = load_jsonl(extra)
        corrected = {r["text"].lower() for r in extra_rows}
        rows = [r for r in rows if r["text"].lower() not in corrected] + extra_rows  # analyst label wins
    if args.limit:
        rows = rows[:args.limit]
    if args.balance_floor > 0:
        rows = balance(rows, args.balance_floor, args.seed)
    dev = load_jsonl(args.dev_file)[:args.dev_limit] if Path(args.dev_file).exists() else []
    print(f"Training rows (after balancing): {len(rows)}  {dict(Counter(r['label'] for r in rows))}")

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(args.base_model, dtype=torch.float32).to(device)
    model.config.use_cache = False
    lora = LoraConfig(task_type="CAUSAL_LM", r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    label_ids = label_first_tokens(tokenizer)

    data = [encode(tokenizer, r, args.max_length) for r in rows]
    loader = torch.utils.data.DataLoader(data, batch_size=args.batch_size, shuffle=True,
                                         collate_fn=lambda b: collate(b, tokenizer.pad_token_id))
    steps_per_epoch = math.ceil(len(loader) / args.grad_accum)
    total_steps = max(1, int(steps_per_epoch * args.epochs))
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(0.03 * total_steps), total_steps)
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history, dev_history = [], []
    if dev:
        acc = dev_accuracy(model, tokenizer, dev, device, label_ids)
        dev_history.append({"step": 0, "dev_accuracy": round(acc, 4)})
        print(f"dev accuracy before training: {acc:.3f}")
    model.train()
    step, t0, running, last_log = 0, time.time(), 0.0, 0
    done = False
    while not done:
        for i, batch in enumerate(loader):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                loss = model(**batch).loss / args.grad_accum
            scaler.scale(loss).backward()
            running += loss.item()
            if (i + 1) % args.grad_accum:
                continue
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            step += 1
            if step % 20 == 0 or step == total_steps:
                history.append({"step": step, "loss": round(running / (step - last_log), 4)})
                print(f"step {step}/{total_steps}  loss {history[-1]['loss']:.4f}  {time.time() - t0:.0f}s")
                running, last_log = 0.0, step
            if dev and (step % steps_per_epoch == 0 or step == total_steps):
                acc = dev_accuracy(model, tokenizer, dev, device, label_ids)
                dev_history.append({"step": step, "dev_accuracy": round(acc, 4)})
                print(f"dev accuracy at step {step}: {acc:.3f}")
            if step >= total_steps:
                done = True
                break

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    info = {
        "base_model": args.base_model,
        "train_rows": len(rows),
        "label_counts": dict(Counter(r["label"] for r in rows)),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "total_parameters": sum(p.numel() for p in model.parameters()),
        "steps": step,
        "seconds": round(time.time() - t0, 1),
        "device": device,
        "hyperparameters": {k: v for k, v in vars(args).items() if k not in ("train_file", "dev_file", "output_dir")},
        "loss_history": history,
        "dev_history": dev_history,
    }
    (out / "training_info.json").write_text(json.dumps(info, indent=2))
    print(f"Saved adapter to {out}")


if __name__ == "__main__":
    main()
