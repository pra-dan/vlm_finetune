#!/usr/bin/env python3
"""Check that the training env works and that a LoRA step fits on this GPU (B4).

Loads Qwen2.5-VL-3B-Instruct in bf16, freezes everything, and adds LoRA to the
language model only (not the vision tower: its blocks also have gate/up/down_proj
layers, so a plain list of names would catch them). Turns on gradient checkpointing.
Then it runs a few optimizer steps on one image + prompt + answer, with the loss on
the answer tokens only, and prints the peak GPU memory.

It needs no data split: any JPG and any prompt file will do.

Example:
  conda activate vlm-train
  python scripts/check_train_env.py --image some_frame.jpg --answer corner
"""
import argparse
import sys
import time
from pathlib import Path

import torch
from PIL import Image

LM_TARGETS = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--image", type=Path, required=True)
    ap.add_argument("--prompt", type=Path, default=Path("prompts/event_definition.txt"))
    ap.add_argument("--answer", required=True, help="the target answer for this image")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--steps", type=int, default=3)
    args = ap.parse_args()

    import peft
    import transformers
    import trl
    from peft import LoraConfig, get_peft_model
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    print(f"python {sys.version.split()[0]} | torch {torch.__version__} (CUDA {torch.version.cuda}) | "
          f"transformers {transformers.__version__} | peft {peft.__version__} | trl {trl.__version__}")
    print(f"GPU: {torch.cuda.get_device_name(0)}, {torch.cuda.get_device_properties(0).total_memory / 2**30:.2f} GiB")

    t0 = time.time()
    processor = AutoProcessor.from_pretrained(args.model)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda")
    print(f"loaded in {time.time() - t0:.0f} s; weights {torch.cuda.memory_allocated() / 2**30:.2f} GiB")

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.config.use_cache = False
    cfg = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05,
                     target_modules=LM_TARGETS, task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    in_visual = [n for n in trainable if "visual" in n]
    print(f"LoRA r={args.rank}: {len(trainable)} trainable tensors, {n_train / 1e6:.1f}M of {n_all / 1e9:.2f}B "
          f"parameters ({100 * n_train / n_all:.2f}%); in the vision tower: {len(in_visual)}")
    if in_visual or not trainable:
        sys.exit("FAIL: LoRA must be on the language model only")

    # One example: the prompt as the user turn, the label as the assistant turn.
    image = Image.open(args.image).convert("RGB")
    messages = [{"role": "user", "content": [{"type": "image"},
                                             {"type": "text", "text": args.prompt.read_text().strip()}]}]
    prompt_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    full_text = prompt_text + args.answer + "<|im_end|>\n"
    batch = processor(text=[full_text], images=[image], return_tensors="pt").to("cuda")
    n_prompt = processor(text=[prompt_text], images=[image], return_tensors="pt")["input_ids"].shape[1]
    labels = batch["input_ids"].clone()
    labels[:, :n_prompt] = -100  # loss on the answer only
    grid = batch["image_grid_thw"][0].tolist()
    print(f"image {image.size[0]}x{image.size[1]} -> grid {grid} -> {grid[0] * grid[1] * grid[2] // 4} "
          f"image tokens; sequence {batch['input_ids'].shape[1]} tokens, answer {int((labels != -100).sum())}")

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    model.train()
    torch.cuda.reset_peak_memory_stats()
    for step in range(1, args.steps + 1):
        t0 = time.time()
        loss = model(**batch, labels=labels).loss
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        print(f"step {step}: loss {loss.item():.4f}, {time.time() - t0:.2f} s")
    peak = torch.cuda.max_memory_allocated() / 2**30
    reserved = torch.cuda.max_memory_reserved() / 2**30
    print(f"peak memory: {peak:.2f} GiB allocated, {reserved:.2f} GiB reserved by PyTorch")
    print("OK")


if __name__ == "__main__":
    main()
