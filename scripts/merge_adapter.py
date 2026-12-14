#!/usr/bin/env python3
"""Merge a LoRA adapter into the bf16 base model, so it can be served and quantised.

Each adapted weight becomes W + (alpha / rank) * B @ A, stored in bf16 like the rest.

Before saving, the script checks the merge on val frames from the training run. It
compares the base model with the adapter on top against the merged model: the greedy
answers, and the scores the model gives to the first answer token. Rounding to bf16
moves the scores a little; the answers should not change.

  conda activate vlm-train
  python scripts/merge_adapter.py --adapter runs/r16_e1/adapter --out runs/r16_e1/merged
"""
import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from train_lora import Collator, answer_list, generate_answers, load_images, load_processors, load_rows


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", type=Path, required=True, help="adapter folder from train_lora.py")
    ap.add_argument("--out", type=Path, required=True, help="folder for the merged model")
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct", help="the base model")
    ap.add_argument("--val", type=Path,
                    help="frames for the check (default: the run's val_sample.jsonl)")
    ap.add_argument("--check", type=int, default=60, help="number of val frames to check")
    ap.add_argument("--images", type=Path, default=Path("temp/4_class"))
    ap.add_argument("--prompt", type=Path, default=Path("prompts/view_definition.txt"))
    ap.add_argument("--max-pixels", type=int, default=235200)
    args = ap.parse_args()
    args.val = args.val or args.adapter.parent / "val_sample.jsonl"
    return args


@torch.no_grad()
def first_token_scores(model, gen_processor, collator: Collator, rows: list[dict]) -> torch.Tensor:
    """The model's scores (logits) for the first answer token, one row per frame."""
    model.eval()
    scores = []
    for start in range(0, len(rows), 8):
        chunk = rows[start:start + 8]
        batch = gen_processor(text=[collator.prompt_text] * len(chunk),
                              images=load_images(chunk, collator.images_dir),
                              padding=True, return_tensors="pt").to(model.device)
        scores.append(model(**batch).logits[:, -1, :].float().cpu())  # left padding: last is real
    return torch.cat(scores)


def describe(rows, collator, model, gen_processor) -> tuple[torch.Tensor, list[str]]:
    scores = first_token_scores(model, gen_processor, collator, rows)
    answers = generate_answers(model, gen_processor, collator, rows, batch_size=8)
    return scores, answers


def main() -> None:
    args = parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} is not empty")

    prompt = args.prompt.read_text().strip()
    _, gen_processor = load_processors(args.model, args.max_pixels)
    collator = Collator(gen_processor, prompt, args.images)
    val_rows = load_rows(args.val)
    step = max(1, len(val_rows) // args.check)
    rows = val_rows[::step][:args.check]  # spread over the sample, which is sorted by class

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda")
    model = PeftModel.from_pretrained(model, args.adapter)
    scores_before, answers_before = describe(rows, collator, model, gen_processor)

    model = model.merge_and_unload() # <----- merge
    scores_after, answers_after = describe(rows, collator, model, gen_processor)

    leftover = [name for name, _ in model.named_parameters() if "lora" in name]
    dtypes = {str(p.dtype) for p in model.parameters()}
    diff = (scores_after - scores_before).abs()
    same_answers = sum(a == b for a, b in zip(answers_before, answers_after))
    same_top = int((scores_before.argmax(1) == scores_after.argmax(1)).sum())
    allowed = set(answer_list(prompt))
    right_before = sum(a.strip() == r["label"] for a, r in zip(answers_before, rows))
    right_after = sum(a.strip() == r["label"] for a, r in zip(answers_after, rows))
    check = {
        "frames": len(rows),
        "same_answers": same_answers,
        "same_top_first_token": same_top,
        "right_with_adapter": right_before,
        "right_merged": right_after,
        "answers_outside_classes_merged": sum(a.strip() not in allowed for a in answers_after),
        "first_token_score_diff_max": round(float(diff.max()), 4),
        "first_token_score_diff_mean": round(float(diff.mean()), 5),
        "dtypes": sorted(dtypes),
        "lora_parameters_left": len(leftover),
    }
    check["changed"] = [{"path": r["path"], "label": r["label"], "with_adapter": a.strip(),
                         "merged": b.strip()}
                        for r, a, b in zip(rows, answers_before, answers_after) if a != b]
    print(json.dumps(check, indent=2))
    # A changed answer can be bf16 rounding on a frame near the boundary: the test eval in
    # vLLM decides. Leftover LoRA weights, another dtype or answers outside the classes
    # mean the merge itself went wrong.
    if leftover or dtypes != {"torch.bfloat16"} or check["answers_outside_classes_merged"]:
        raise SystemExit("The merge check failed; nothing saved.")

    model.save_pretrained(args.out)
    AutoProcessor.from_pretrained(args.model).save_pretrained(args.out)  # the base's own settings
    (args.out / "merge_check.json").write_text(json.dumps(
        {"base": args.model, "adapter": str(args.adapter), **check}, indent=2) + "\n")
    print(f"Saved the merged model to {args.out}")


if __name__ == "__main__":
    main()
