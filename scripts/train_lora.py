#!/usr/bin/env python3
"""Train a LoRA adapter on Qwen2.5-VL-3B-Instruct for the 3-class camera-view task (B4).

Each training example is one frame, the prompt file as the user turn, and the frame's
label as the answer. The example is laid out exactly like an eval request to vLLM: the
same chat template (with its default system line) and the same image size. --max-pixels
must match the server's max_pixels. The loss is on the answer tokens only.

LoRA goes on the language model only; the vision tower stays frozen. Plain bf16, batch 1
with gradient accumulation and gradient checkpointing: this fits on a 12 GB GPU.

Val: a fixed sample of --val-per-class frames per class, spread over clips, is answered
with greedy decoding and scored with eval.py's strict parser. This happens once before
training (the zero-shot score, measured by the same code) and every --eval-every
optimizer steps. The adapter with the best val macro-F1 is kept. Val is easier than test
(see README): use it to pick a checkpoint and to compare runs, not as the result.

Files in --out (default runs/<name>):
  adapter/           the adapter with the best val macro-F1
  val_sample.jsonl   the val frames used for scoring
  val_history.json   macro-F1, accuracy and F1 per class at each evaluation
  run.json           arguments, versions, git commit, data counts, result
  checkpoint-*/      the latest Trainer checkpoint, for --resume

Examples:
  conda activate vlm-train
  # smoke test: 20 steps, a small val sample, no W&B
  python scripts/train_lora.py --name smoke --max-steps 20 --val-per-class 8 --eval-every 10
  # first real run, logged to Weights & Biases
  python scripts/train_lora.py --name r16_e1 --wandb
"""
import argparse
import collections
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path

import torch
from PIL import Image

LM_TARGETS = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"
INVALID = "<invalid>"


# ---------------------------------------------------------------- data
def load_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path) if line.strip()]


def answer_list(prompt: str) -> list[str]:
    """Labels from the line 'Answer with exactly one label from: a, b, c' (as in eval.py)."""
    m = re.search(r"label from:\s*(.+)", prompt, re.IGNORECASE)
    return [t.strip(" .").lower() for t in m[1].split(",") if t.strip(" .")] if m else []


def parse(text: str | None, allowed: set[str]) -> str:
    """The strict parser of eval.py."""
    t = (text or "").strip().lower().strip("`'\"* \n")
    t = t[:-1].strip() if t.endswith(".") else t
    return t if t in allowed else INVALID


def val_sample(rows: list[dict], per_class: int, seed: int) -> list[dict]:
    """Per class, take one frame per clip in turn (clips in random order) until per_class frames."""
    rng = random.Random(seed)
    out = []
    for c in sorted({r["label"] for r in rows}):
        by_clip = collections.defaultdict(list)
        for r in rows:
            if r["label"] == c:
                by_clip[r["clip"]].append(r)
        clips = list(by_clip.values())
        rng.shuffle(clips)
        for frames in clips:
            rng.shuffle(frames)
        picked = []
        for k in range(max(len(f) for f in clips)):
            picked += [f[k] for f in clips if k < len(f)][:per_class - len(picked)]
            if len(picked) == per_class:
                break
        out += picked
    return out


class Collator:
    """Builds the chat-formatted batch. Loss only on the answer and the <|im_end|> after it."""

    def __init__(self, processor, prompt: str, images: Path):
        self.processor = processor  # must pad on the right (see __call__)
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        self.prompt_text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        self.images = images
        self.im_start = processor.tokenizer.convert_tokens_to_ids("<|im_start|>")

    def load(self, rows: list[dict]) -> list[Image.Image]:
        return [Image.open(self.images / r["path"]).convert("RGB") for r in rows]

    def __call__(self, rows: list[dict]) -> dict:
        texts = [self.prompt_text + r["label"] + "<|im_end|>" for r in rows]
        batch = self.processor(text=texts, images=self.load(rows), padding=True, return_tensors="pt")
        labels = torch.full_like(batch["input_ids"], -100)
        for i, ids in enumerate(batch["input_ids"]):
            start = int((ids == self.im_start).nonzero()[-1]) + 3  # <|im_start|> assistant \n
            end = int(batch["attention_mask"][i].sum())  # right padding: real tokens come first
            labels[i, start:end] = ids[start:end]
        batch["labels"] = labels
        return batch


# ---------------------------------------------------------------- val scoring
def scores(y_true: list[str], y_pred: list[str], classes: list[str]) -> dict:
    """Macro-F1 over the classes, as in eval.py (an invalid answer counts as wrong)."""
    f1 = {}
    for c in classes:
        tp = sum(t == c and p == c for t, p in zip(y_true, y_pred))
        fp = sum(t != c and p == c for t, p in zip(y_true, y_pred))
        fn = sum(t == c and p != c for t, p in zip(y_true, y_pred))
        f1[c] = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0
    return {"macro_f1": sum(f1.values()) / len(classes),
            "accuracy": sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true),
            "invalid": sum(p == INVALID for p in y_pred),
            **{f"f1_{c}": v for c, v in f1.items()}}


@torch.no_grad()
def answer(model, gen_processor, collator: Collator, rows: list[dict], batch_size: int) -> list[str]:
    """Greedy answers, as raw text. gen_processor pads on the left, as generation needs."""
    was_training = model.training
    model.eval()
    out = []
    for i in range(0, len(rows), batch_size):
        chunk = rows[i:i + batch_size]
        batch = gen_processor(text=[collator.prompt_text] * len(chunk), images=collator.load(chunk),
                              padding=True, return_tensors="pt").to(model.device)
        ids = model.generate(**batch, max_new_tokens=16, do_sample=False, use_cache=True)
        out += gen_processor.batch_decode(ids[:, batch["input_ids"].shape[1]:], skip_special_tokens=True)
    model.train(was_training)
    return out


# ---------------------------------------------------------------- main
def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="run name: output folder and W&B run name")
    ap.add_argument("--out", type=Path, help="output folder (default runs/<name>)")
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--train", type=Path, default=Path("splits/4class/train.jsonl"))
    ap.add_argument("--val", type=Path, default=Path("splits/4class/val.jsonl"))
    ap.add_argument("--images", type=Path, default=Path("temp/4_class"))
    ap.add_argument("--prompt", type=Path, default=Path("prompts/view_definition.txt"))
    ap.add_argument("--max-pixels", type=int, default=235200, help="same as the vLLM server's max_pixels")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, help="LoRA alpha (default 2 x rank)")
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=float, default=1)
    ap.add_argument("--max-steps", type=int, default=0, help="stop after N optimizer steps (smoke test)")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--warmup", type=float, default=0.03, help="share of the steps used for warm-up")
    ap.add_argument("--val-per-class", type=int, default=100)
    ap.add_argument("--eval-every", type=int, default=0, help="optimizer steps (default: 4 times per epoch)")
    ap.add_argument("--eval-batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4, help="data loader processes")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--wandb", action="store_true", help="log to Weights & Biases")
    ap.add_argument("--wandb-project", default="vlm-view-lora")
    ap.add_argument("--resume", action="store_true", help="continue from the latest checkpoint in --out")
    args = ap.parse_args()
    args.out = args.out or Path("runs") / args.name
    sys.stdout.reconfigure(line_buffering=True)  # print lines reach a log file at once
    args.alpha = args.alpha or 2 * args.rank

    import peft
    import transformers
    from peft import LoraConfig, get_peft_model
    from transformers import (AutoProcessor, Qwen2_5_VLForConditionalGeneration, Trainer,
                              TrainingArguments, set_seed)

    if args.out.exists() and any(args.out.glob("checkpoint-*")) and not args.resume:
        sys.exit(f"{args.out} already has checkpoints. Use --resume, or another --name.")
    args.out.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)

    # ---- data
    prompt = args.prompt.read_text().strip()
    allowed = set(answer_list(prompt))
    train_rows = load_rows(args.train)
    val_rows = val_sample(load_rows(args.val), args.val_per_class, args.seed)
    classes = sorted({r["label"] for r in train_rows})
    if set(classes) - allowed or {r["label"] for r in val_rows} - allowed:
        sys.exit(f"Labels not in the prompt's answer list {sorted(allowed)}")
    missing = [r["path"] for r in train_rows + val_rows if not (args.images / r["path"]).exists()]
    if missing:
        sys.exit(f"{len(missing)} images not found under {args.images}, e.g. {missing[0]}")
    with open(args.out / "val_sample.jsonl", "w") as fh:
        fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in val_rows)

    steps_per_epoch = math.ceil(len(train_rows) / (args.batch * args.grad_accum))
    total_steps = args.max_steps or math.ceil(steps_per_epoch * args.epochs)
    eval_every = args.eval_every or max(1, steps_per_epoch // 4)
    print(f"train: {len(train_rows)} frames {dict(collections.Counter(r['label'] for r in train_rows))}")
    print(f"val sample: {len(val_rows)} frames {dict(collections.Counter(r['label'] for r in val_rows))}")
    print(f"{total_steps} optimizer steps of {args.batch * args.grad_accum} frames; val every {eval_every}")

    # ---- model
    train_proc = AutoProcessor.from_pretrained(args.model, max_pixels=args.max_pixels)
    gen_proc = AutoProcessor.from_pretrained(args.model, max_pixels=args.max_pixels)
    train_proc.tokenizer.padding_side = "right"
    gen_proc.tokenizer.padding_side = "left"
    if train_proc.image_processor.size["longest_edge"] != args.max_pixels:
        sys.exit("The processor ignored max_pixels: the images would not match eval.")

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout,
                                             target_modules=LM_TARGETS, task_type="CAUSAL_LM"))
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    if not trainable or any("visual" in n for n in trainable):
        sys.exit("LoRA must be on the language model only")
    model.print_trainable_parameters()

    collator = Collator(train_proc, prompt, args.images)
    first = collator(train_rows[:1])
    n_img = int((first["input_ids"] == train_proc.tokenizer.convert_tokens_to_ids("<|image_pad|>")).sum())
    target = train_proc.tokenizer.decode(first["labels"][0][first["labels"][0] != -100])
    print(f"example: {first['input_ids'].shape[1]} tokens, {n_img} image tokens, loss on {target!r}")
    if target != train_rows[0]["label"] + "<|im_end|>":
        sys.exit("The loss mask does not cover exactly the answer.")

    # ---- val scoring, used as the Trainer's evaluation
    history_file = args.out / "val_history.json"
    history = json.loads(history_file.read_text()) if args.resume and history_file.exists() else []

    def score_val(step: int) -> dict:
        t0 = time.time()
        raw = answer(model, gen_proc, collator, val_rows, args.eval_batch)
        m = scores([r["label"] for r in val_rows], [parse(t, allowed) for t in raw], classes)
        m["seconds"] = round(time.time() - t0, 1)
        history.append({"step": step, **m})
        history_file.write_text(json.dumps(history, indent=2) + "\n")
        print(f"val step {step}: macro-F1 {m['macro_f1']:.3f}, accuracy {m['accuracy']:.3f}, "
              f"invalid {m['invalid']}, " + ", ".join(f"{c} {m['f1_' + c]:.2f}" for c in classes)
              + f" ({m['seconds']} s)")
        trained = [h for h in history if h["step"] > 0]
        if step > 0 and m["macro_f1"] >= max(h["macro_f1"] for h in trained):
            model.save_pretrained(args.out / "adapter")
            print(f"  best so far: saved {args.out / 'adapter'}")
        return m

    class ViewTrainer(Trainer):
        def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
            m = score_val(self.state.global_step)
            metrics = {f"{metric_key_prefix}_{k}": v for k, v in m.items()}
            self.log(metrics)
            self.control = self.callback_handler.on_evaluate(self.args, self.state, self.control, metrics)
            return metrics

    if args.wandb:
        os.environ.setdefault("WANDB_PROJECT", args.wandb_project)
    targs = TrainingArguments(
        output_dir=str(args.out), run_name=args.name, seed=args.seed,
        per_device_train_batch_size=args.batch, gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs, max_steps=args.max_steps or -1,
        learning_rate=args.lr, lr_scheduler_type="cosine", warmup_steps=round(args.warmup * total_steps),
        weight_decay=0.0, bf16=True, logging_steps=10,
        eval_strategy="steps", eval_steps=eval_every, save_strategy="steps", save_steps=eval_every,
        save_total_limit=1, dataloader_num_workers=args.workers, remove_unused_columns=False,
        report_to=["wandb"] if args.wandb else "none")
    trainer = ViewTrainer(model=model, args=targs, train_dataset=train_rows, eval_dataset=val_rows,
                          data_collator=collator)

    t0 = time.time()
    if not args.resume:
        trainer.evaluate()  # step 0: the zero-shot score, by the same code
    torch.cuda.reset_peak_memory_stats()
    trainer.train(resume_from_checkpoint=True if args.resume else None)
    if history[-1]["step"] != trainer.state.global_step:
        trainer.evaluate()
    train_time = time.time() - t0

    zero = next((h for h in history if h["step"] == 0), None)
    best = max((h for h in history if h["step"] > 0), key=lambda h: h["macro_f1"])
    info = {"args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "git_commit": git_commit(), "versions": {"torch": torch.__version__, "transformers":
            transformers.__version__, "peft": peft.__version__}, "gpu": torch.cuda.get_device_name(0),
            "n_train": len(train_rows), "train_per_class": dict(collections.Counter(r["label"] for r in train_rows)),
            "n_val_sample": len(val_rows), "optimizer_steps": trainer.state.global_step,
            "image_tokens": n_img, "peak_memory_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            "minutes": round(train_time / 60, 1), "val_zero_shot": zero, "val_best": best}
    (args.out / "run.json").write_text(json.dumps(info, indent=2) + "\n")

    print(f"\nDone in {train_time / 60:.0f} min, peak memory {info['peak_memory_gib']} GiB.")
    if zero:
        verdict = "beats" if best["macro_f1"] > zero["macro_f1"] else "does NOT beat"
        print(f"Best adapter (step {best['step']}) val macro-F1 {best['macro_f1']:.3f} {verdict} "
              f"zero-shot {zero['macro_f1']:.3f}, on the same {len(val_rows)} val frames.")
    print(f"Adapter: {args.out / 'adapter'}")


if __name__ == "__main__":
    main()
