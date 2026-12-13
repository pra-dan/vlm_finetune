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

The code is in this order: settings, data, model, val scoring, training, report, main.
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

import peft
import torch
import transformers
from peft import LoraConfig, get_peft_model
from PIL import Image
from transformers import (AutoProcessor, Qwen2_5_VLForConditionalGeneration, Trainer,
                          TrainingArguments, set_seed)

# The layers that get LoRA. PEFT requires the pattern to match a layer's whole name, e.g.
# model.language_model.layers.0.self_attn.q_proj. The "language_model" part matters: the
# vision tower has MLP layers with the same names, and they must stay frozen.
LM_TARGETS = (
    r".*language_model.*\."
    r"(q_proj|k_proj|v_proj|o_proj"    # attention
    r"|gate_proj|up_proj|down_proj)$"  # MLP
)

END_OF_TURN = "<|im_end|>"  # closes every chat turn
IGNORE = -100               # a label with this value is left out of the loss
INVALID = "<invalid>"       # stands for a model answer that is not a class name


# ---------------------------------------------------------------- settings
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)

    # the run
    ap.add_argument("--name", required=True, help="run name: output folder and W&B run name")
    ap.add_argument("--out", type=Path, help="output folder (default runs/<name>)")

    # inputs
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--train", type=Path, default=Path("splits/4class/train.jsonl"))
    ap.add_argument("--val", type=Path, default=Path("splits/4class/val.jsonl"))
    ap.add_argument("--images", type=Path, default=Path("temp/4_class"),
                    help="folder that the paths in the manifests start from")
    ap.add_argument("--prompt", type=Path, default=Path("prompts/view_definition.txt"))
    ap.add_argument("--max-pixels", type=int, default=235200,
                    help="same as the vLLM server's max_pixels")

    # LoRA
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, help="LoRA alpha (default 2 x rank)")
    ap.add_argument("--dropout", type=float, default=0.05)

    # optimisation
    ap.add_argument("--lr", type=float, default=1e-4, help="peak learning rate")
    ap.add_argument("--epochs", type=float, default=1)
    ap.add_argument("--max-steps", type=int, default=0,
                    help="stop after N optimizer steps (smoke test)")
    ap.add_argument("--batch", type=int, default=1, help="frames per forward pass")
    ap.add_argument("--grad-accum", type=int, default=16,
                    help="forward passes per optimizer step")
    ap.add_argument("--warmup", type=float, default=0.03,
                    help="share of the steps used for warm-up")

    # evaluation during training
    ap.add_argument("--val-per-class", type=int, default=100)
    ap.add_argument("--eval-every", type=int, default=0,
                    help="optimizer steps (default: 4 times per epoch)")
    ap.add_argument("--eval-batch", type=int, default=8)

    # everything else
    ap.add_argument("--workers", type=int, default=4, help="data loader processes")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--wandb", action="store_true", help="log to Weights & Biases")
    ap.add_argument("--wandb-project", default="vlm-view-lora")
    ap.add_argument("--resume", action="store_true",
                    help="continue from the latest checkpoint in --out")

    args = ap.parse_args()
    # defaults that depend on other arguments
    args.out = args.out or Path("runs") / args.name
    args.alpha = args.alpha or 2 * args.rank
    return args


# ---------------------------------------------------------------- data
def load_rows(path: Path) -> list[dict]:
    """A manifest: one JSON object per line, with "path", "label" and "clip"."""
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_images(rows: list[dict], images_dir: Path) -> list[Image.Image]:
    return [Image.open(images_dir / row["path"]).convert("RGB") for row in rows]


def count_per_class(rows: list[dict]) -> dict[str, int]:
    return dict(collections.Counter(row["label"] for row in rows))


def answer_list(prompt: str) -> list[str]:
    """Labels from the line 'Answer with exactly one label from: a, b, c' (as in eval.py)."""
    match = re.search(r"label from:\s*(.+)", prompt, re.IGNORECASE)
    if not match:
        return []
    labels = [part.strip(" .").lower() for part in match[1].split(",")]
    return [label for label in labels if label]


def parse_answer(text: str | None, allowed: set[str]) -> str:
    """The strict parser of eval.py: the answer must be exactly one class name."""
    answer = (text or "").strip().lower()
    answer = answer.strip("`'\"* \n")  # quotes and markdown around the name are fine
    if answer.endswith("."):
        answer = answer[:-1].strip()
    return answer if answer in allowed else INVALID


def val_sample(rows: list[dict], per_class: int, seed: int) -> list[dict]:
    """Pick per_class frames of each class, spread over as many clips as possible.

    Frames of one clip look alike, so this takes one frame from every clip (in random
    order), then a second one from every clip, and so on.
    """
    rng = random.Random(seed)
    sample = []
    for label in sorted({row["label"] for row in rows}):
        frames_by_clip = collections.defaultdict(list)
        for row in rows:
            if row["label"] == label:
                frames_by_clip[row["clip"]].append(row)

        clips = list(frames_by_clip.values())
        rng.shuffle(clips)
        for frames in clips:
            rng.shuffle(frames)

        picked = []
        longest_clip = max(len(frames) for frames in clips)
        for turn in range(longest_clip):
            this_turn = [frames[turn] for frames in clips if turn < len(frames)]
            still_needed = per_class - len(picked)
            picked += this_turn[:still_needed]
            if len(picked) == per_class:
                break
        sample += picked
    return sample


def load_data(args: argparse.Namespace, allowed: set[str]) -> tuple[list[dict], list[dict]]:
    """The train rows and the val sample, checked before anything slow starts."""
    train_rows = load_rows(args.train)
    val_rows = val_sample(load_rows(args.val), args.val_per_class, args.seed)

    used_labels = {row["label"] for row in train_rows + val_rows}
    if used_labels - allowed:
        sys.exit(f"Labels not in the prompt's answer list {sorted(allowed)}")

    missing = [row["path"] for row in train_rows + val_rows
               if not (args.images / row["path"]).exists()]
    if missing:
        sys.exit(f"{len(missing)} images not found under {args.images}, e.g. {missing[0]}")

    # keep a record of which frames the val scores are measured on
    with open(args.out / "val_sample.jsonl", "w") as fh:
        for row in val_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return train_rows, val_rows


class Collator:
    """Turns a list of rows into one training batch (the DataLoader's collate_fn).

    Each example is the chat the server would see, followed by the true label:
        system turn, user turn (image and prompt), assistant turn (label and <|im_end|>)
    The loss is only on the label and the <|im_end|> after it.
    """

    def __init__(self, processor, prompt: str, images_dir: Path):
        self.processor = processor  # must pad on the right (see _keep_answer_only)
        self.images_dir = images_dir
        self.im_start_id = processor.tokenizer.convert_tokens_to_ids("<|im_start|>")

        user_turn = {"role": "user",
                     "content": [{"type": "image"}, {"type": "text", "text": prompt}]}
        # Ends with "<|im_start|>assistant\n", ready for the answer to follow.
        self.prompt_text = processor.apply_chat_template(
            [user_turn], tokenize=False, add_generation_prompt=True)

    def __call__(self, rows: list[dict]) -> dict:
        texts = [self.prompt_text + row["label"] + END_OF_TURN for row in rows]
        images = load_images(rows, self.images_dir)
        batch = self.processor(text=texts, images=images, padding=True, return_tensors="pt")
        batch["labels"] = self._keep_answer_only(batch["input_ids"], batch["attention_mask"])
        return batch

    def _keep_answer_only(self, input_ids, attention_mask):
        """A copy of input_ids with everything except the assistant's reply set to IGNORE."""
        labels = torch.full_like(input_ids, IGNORE)
        for i, ids in enumerate(input_ids):
            last_turn_start = int((ids == self.im_start_id).nonzero()[-1])
            answer_start = last_turn_start + 3  # skip <|im_start|>, "assistant", "\n"
            answer_end = int(attention_mask[i].sum())  # right padding: real tokens come first
            labels[i, answer_start:answer_end] = ids[answer_start:answer_end]
        return labels


# ---------------------------------------------------------------- model
def load_processors(model_name: str, max_pixels: int):
    """Two copies: padding goes on the right for training and on the left for generation."""
    train_processor = AutoProcessor.from_pretrained(model_name, max_pixels=max_pixels)
    train_processor.tokenizer.padding_side = "right"

    gen_processor = AutoProcessor.from_pretrained(model_name, max_pixels=max_pixels)
    gen_processor.tokenizer.padding_side = "left"

    if train_processor.image_processor.size["longest_edge"] != max_pixels:
        sys.exit("The processor ignored max_pixels: the images would not match eval.")
    return train_processor, gen_processor


def load_model(args: argparse.Namespace):
    """The base model on the GPU, frozen, with LoRA added to the language model."""
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="sdpa")
    model = model.to("cuda")  # the skeleton for our weights

    # Save memory: recompute activations in the backward pass instead of storing them.
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()  # checkpointing needs this when early layers are frozen
    model.config.use_cache = False      # the KV cache is only useful when generating

    lora_config = LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout,
                             target_modules=LM_TARGETS, task_type="CAUSAL_LM")
    model = get_peft_model(model, lora_config)  # only the LoRA matrices are trainable

    trainable = [name for name, param in model.named_parameters() if param.requires_grad]
    if not trainable or any("visual" in name for name in trainable):
        sys.exit("LoRA must be on the language model only")
    model.print_trainable_parameters()
    return model


def check_first_example(collator: Collator, processor, row: dict) -> int:
    """Build one example, check what the loss covers, and return its number of image tokens."""
    batch = collator([row])
    input_ids, labels = batch["input_ids"][0], batch["labels"][0]

    image_pad_id = processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    n_image_tokens = int((input_ids == image_pad_id).sum())
    target = processor.tokenizer.decode(labels[labels != IGNORE])
    print(f"example: {len(input_ids)} tokens, {n_image_tokens} image tokens, loss on {target!r}")

    if target != row["label"] + END_OF_TURN:
        sys.exit("The loss mask does not cover exactly the answer.")
    return n_image_tokens


# ---------------------------------------------------------------- val scoring
def scores(y_true: list[str], y_pred: list[str], classes: list[str]) -> dict:
    """Macro-F1 over the classes, as in eval.py (an invalid answer counts as wrong)."""
    pairs = list(zip(y_true, y_pred))
    f1 = {}
    for c in classes:
        true_pos = sum(truth == c and pred == c for truth, pred in pairs)
        false_pos = sum(truth != c and pred == c for truth, pred in pairs)
        false_neg = sum(truth == c and pred != c for truth, pred in pairs)
        denominator = 2 * true_pos + false_pos + false_neg
        f1[c] = 2 * true_pos / denominator if denominator else 0.0

    result = {
        "macro_f1": sum(f1.values()) / len(classes),
        "accuracy": sum(truth == pred for truth, pred in pairs) / len(pairs),
        "invalid": sum(pred == INVALID for pred in y_pred),
    }
    for c in classes:
        result[f"f1_{c}"] = f1[c]
    return result


@torch.no_grad()
def generate_answers(model, gen_processor, collator: Collator, rows: list[dict],
                     batch_size: int) -> list[str]:
    """Greedy answers, as raw text. gen_processor pads on the left, as generation needs."""
    was_training = model.training
    model.eval()
    answers = []
    for start in range(0, len(rows), batch_size):
        chunk = rows[start:start + batch_size]
        batch = gen_processor(text=[collator.prompt_text] * len(chunk),
                              images=load_images(chunk, collator.images_dir),
                              padding=True, return_tensors="pt").to(model.device)
        output_ids = model.generate(**batch, max_new_tokens=16, do_sample=False, use_cache=True)
        prompt_length = batch["input_ids"].shape[1]
        answers += gen_processor.batch_decode(output_ids[:, prompt_length:],
                                              skip_special_tokens=True)
    model.train(was_training)
    return answers


class ValScorer:
    """Scores the model on the val sample, records the history and saves the best adapter."""

    def __init__(self, args: argparse.Namespace, model, gen_processor, collator: Collator,
                 val_rows: list[dict], classes: list[str], allowed: set[str]):
        self.model = model
        self.gen_processor = gen_processor
        self.collator = collator
        self.val_rows = val_rows
        self.classes = classes
        self.allowed = allowed
        self.batch_size = args.eval_batch
        self.adapter_dir = args.out / "adapter"
        self.history_file = args.out / "val_history.json"

        self.history = []
        if args.resume and self.history_file.exists():
            self.history = json.loads(self.history_file.read_text())

    def __call__(self, step: int) -> dict:
        started = time.time()
        raw = generate_answers(self.model, self.gen_processor, self.collator,
                               self.val_rows, self.batch_size)
        y_true = [row["label"] for row in self.val_rows]
        y_pred = [parse_answer(text, self.allowed) for text in raw]
        result = scores(y_true, y_pred, self.classes)
        result["seconds"] = round(time.time() - started, 1)

        self.history.append({"step": step, **result})
        self.history_file.write_text(json.dumps(self.history, indent=2) + "\n")
        self._print(step, result)
        self._save_if_best(step, result)
        return result

    def _print(self, step: int, result: dict) -> None:
        per_class = ", ".join(f"{c} {result['f1_' + c]:.2f}" for c in self.classes)
        print(f"val step {step}: macro-F1 {result['macro_f1']:.3f}, "
              f"accuracy {result['accuracy']:.3f}, invalid {result['invalid']}, "
              f"{per_class} ({result['seconds']} s)")

    def _save_if_best(self, step: int, result: dict) -> None:
        if step == 0:  # nothing has been trained yet
            return
        best_so_far = max(h["macro_f1"] for h in self.history if h["step"] > 0)
        if result["macro_f1"] >= best_so_far:
            self.model.save_pretrained(self.adapter_dir)
            print(f"  best so far: saved {self.adapter_dir}")


# ---------------------------------------------------------------- training
class ViewTrainer(Trainer):
    """A Trainer whose evaluation is ours: generate the answers and score them."""

    def __init__(self, scorer: ValScorer, **trainer_kwargs):
        super().__init__(**trainer_kwargs)
        self.scorer = scorer

    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
        result = self.scorer(self.state.global_step)
        metrics = {f"{metric_key_prefix}_{name}": value for name, value in result.items()}
        self.log(metrics)
        self.control = self.callback_handler.on_evaluate(
            self.args, self.state, self.control, metrics)
        return metrics


def plan_steps(args: argparse.Namespace, n_frames: int) -> tuple[int, int]:
    """Number of optimizer steps in the run, and how many steps lie between evaluations."""
    frames_per_step = args.batch * args.grad_accum
    steps_per_epoch = math.ceil(n_frames / frames_per_step)
    total_steps = args.max_steps or math.ceil(steps_per_epoch * args.epochs)
    eval_every = args.eval_every or max(1, steps_per_epoch // 4)
    print(f"{total_steps} optimizer steps of {frames_per_step} frames; val every {eval_every}")
    return total_steps, eval_every


def training_arguments(args: argparse.Namespace, total_steps: int,
                       eval_every: int) -> TrainingArguments:
    if args.wandb:
        os.environ.setdefault("WANDB_PROJECT", args.wandb_project)
    return TrainingArguments(
        output_dir=str(args.out),
        run_name=args.name,
        seed=args.seed,
        report_to=["wandb"] if args.wandb else "none",
        logging_steps=10,
        # how much data per step, and for how long
        per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps or -1,  # -1: go by the epochs
        dataloader_num_workers=args.workers,
        remove_unused_columns=False,     # our rows go to the Collator unchanged
        # optimiser
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=round(args.warmup * total_steps),
        weight_decay=0.0,
        bf16=True,
        # evaluate and checkpoint at the same steps, keeping only the latest checkpoint
        eval_strategy="steps",
        eval_steps=eval_every,
        save_strategy="steps",
        save_steps=eval_every,
        save_total_limit=1,
    )


def train(trainer: ViewTrainer, scorer: ValScorer, resume: bool) -> None:
    if not resume:
        trainer.evaluate()  # step 0: the zero-shot score, by the same code
    torch.cuda.reset_peak_memory_stats()
    trainer.train(resume_from_checkpoint=True if resume else None)
    if scorer.history[-1]["step"] != trainer.state.global_step:
        trainer.evaluate()  # score the final weights too


# ---------------------------------------------------------------- report
def git_commit() -> str | None:
    try:
        done = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, check=True)
        return done.stdout.strip()
    except Exception:
        return None


def write_run_info(args: argparse.Namespace, history: list[dict], train_rows: list[dict],
                   n_val: int, steps_done: int, n_image_tokens: int, seconds: float) -> dict:
    """Save what is needed to reproduce and compare the run to run.json."""
    zero_shot = next((h for h in history if h["step"] == 0), None)
    best = max((h for h in history if h["step"] > 0), key=lambda h: h["macro_f1"])
    info = {
        "args": {name: str(value) if isinstance(value, Path) else value
                 for name, value in vars(args).items()},
        "git_commit": git_commit(),
        "versions": {"torch": torch.__version__,
                     "transformers": transformers.__version__,
                     "peft": peft.__version__},
        "gpu": torch.cuda.get_device_name(0),
        "n_train": len(train_rows),
        "train_per_class": count_per_class(train_rows),
        "n_val_sample": n_val,
        "optimizer_steps": steps_done,
        "image_tokens": n_image_tokens,
        "peak_memory_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "minutes": round(seconds / 60, 1),
        "val_zero_shot": zero_shot,
        "val_best": best,
    }
    (args.out / "run.json").write_text(json.dumps(info, indent=2) + "\n")
    return info


def print_summary(info: dict, adapter_dir: Path, seconds: float) -> None:
    print(f"\nDone in {seconds / 60:.0f} min, peak memory {info['peak_memory_gib']} GiB.")
    zero_shot, best = info["val_zero_shot"], info["val_best"]
    if zero_shot:
        verdict = "beats" if best["macro_f1"] > zero_shot["macro_f1"] else "does NOT beat"
        print(f"Best adapter (step {best['step']}) val macro-F1 {best['macro_f1']:.3f} {verdict} "
              f"zero-shot {zero_shot['macro_f1']:.3f}, "
              f"on the same {info['n_val_sample']} val frames.")
    print(f"Adapter: {adapter_dir}")


# ---------------------------------------------------------------- main
def main() -> None:
    args = parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # print lines reach a log file at once

    if args.out.exists() and any(args.out.glob("checkpoint-*")) and not args.resume:
        sys.exit(f"{args.out} already has checkpoints. Use --resume, or another --name.")
    args.out.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)

    # data
    prompt = args.prompt.read_text().strip()
    allowed = set(answer_list(prompt))
    train_rows, val_rows = load_data(args, allowed)
    classes = sorted({row["label"] for row in train_rows})
    print(f"train: {len(train_rows)} frames {count_per_class(train_rows)}")
    print(f"val sample: {len(val_rows)} frames {count_per_class(val_rows)}")
    total_steps, eval_every = plan_steps(args, len(train_rows))

    # model
    train_processor, gen_processor = load_processors(args.model, args.max_pixels)
    model = load_model(args)
    collator = Collator(train_processor, prompt, args.images)
    n_image_tokens = check_first_example(collator, train_processor, train_rows[0])

    # training
    scorer = ValScorer(args, model, gen_processor, collator, val_rows, classes, allowed)
    trainer = ViewTrainer(
        scorer=scorer,
        model=model,
        args=training_arguments(args, total_steps, eval_every),
        train_dataset=train_rows,
        eval_dataset=val_rows,
        data_collator=collator,
    )
    started = time.time()
    train(trainer, scorer, args.resume)
    seconds = time.time() - started

    # report
    info = write_run_info(args, scorer.history, train_rows, len(val_rows),
                          trainer.state.global_step, n_image_tokens, seconds)
    print_summary(info, args.out / "adapter", seconds)


if __name__ == "__main__":
    main()
