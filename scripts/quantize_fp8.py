#!/usr/bin/env python3
"""Quantise the merged model's language model to FP8 (B5). The vision tower stays bf16.

Scheme FP8_DYNAMIC from llm-compressor: the weights of the language model's linear layers
are stored in FP8 with one scale per output channel, and vLLM converts the activations to
FP8 on the fly, one scale per token. No calibration data is needed.

Kept in bf16: the vision tower and its merger (as in Qwen's own AWQ checkpoint), and
lm_head, which shares its weights with the token embeddings.

  conda activate quant   # llm-compressor; separate from the vLLM and training envs
  python scripts/quantize_fp8.py --model runs/r16_e1/merged --out runs/r16_e1/merged-fp8
"""
import argparse
import shutil
from pathlib import Path

from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier
from transformers import Qwen2_5_VLForConditionalGeneration

KEEP_IN_BF16 = ["re:.*lm_head", "re:.*visual.*"]
# The tokenizer and image settings, copied unchanged from the merged model.
PROCESSOR_FILES = ["chat_template.jinja", "processor_config.json", "tokenizer_config.json",
                   "tokenizer.json"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, required=True, help="the merged bf16 model")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} is not empty")

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(args.model, dtype="auto")
    recipe = QuantizationModifier(targets="Linear", scheme="FP8_DYNAMIC", ignore=KEEP_IN_BF16)
    oneshot(model=model, recipe=recipe)

    model.save_pretrained(args.out, save_compressed=True)
    for name in PROCESSOR_FILES:
        shutil.copy2(args.model / name, args.out / name)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
