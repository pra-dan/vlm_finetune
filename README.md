An attempt to create a LoRA adapter for `Qwen/Qwen2.5-VL-3B-Instruct` that classifies soccer broadcast frames. Trying to answer:

> Can one 3B VLM call replace a dedicated scene classifier, and what does it cost to serve?

## Data

### First attempt: a public dataset (dropped)

I started with the event set of *A comprehensive dataset of soccer event images for advancing automatic recognition systems* (Data in Brief vol. 60, 2025, doi:10.1016/j.dib.2025.111518, [Kaggle](https://www.kaggle.com/datasets/005581f2d144a3d7e11deba40f56b8c4c1efd7c8529865ba2c290369428322e1)): 640×360 frames, nine event classes. Each clip carries one event label, but many of its frames do not show the event. When I hand-checked the 360 test frames, 24% of the labels were wrong or unsure (62% for `goal`). On the 291 frames that were left, the 3B scored 0.477 macro-F1 zero-shot and the 7B (AWQ) 0.446. The test set was too small and noisy to tell the two apart (7B − 3B = −0.031, 95% interval −0.120 to +0.108). Train and val have the same noise, and an adapter would learn it, so I switched to private data.

### Own data: three camera views

13,580 frames from broadcast footage, labelled by hand into three classes. The full definitions are in [prompts/view_definition.txt](prompts/view_definition.txt):

| class | what the frame shows |
|---|---|
| `gameplay_wide` | play from the main high camera, far from the action; the players look small |
| `gameplay_focus` | play from a closer, lower or zoomed camera; the ball and the players around it fill much of the frame |
| `player_focus` | one or a few people (player, referee, coach) are the subject, not the play |

The frames are mostly 1920×1080 (some 1280×720). The images are not in this repo. The split manifests (`splits/4class/`) and the script that builds them (`scripts/split_4class.py`) are not in it either; they are kept local.

| split | gameplay_focus | gameplay_wide | player_focus | total | clips |
|---|--:|--:|--:|--:|--:|
| train | 1,153 | 4,277 | 1,896 | 7,326 | 758 |
| val | 264 | 1,938 | 674 | 2,876 | 268 |
| test | 100 | 100 | 100 | 300 | 284 |


## Eval

[eval.py](scripts/eval.py) sends each test frame with the prompt to a vLLM server (temperature 0) and saves the raw and parsed answers. It prints macro-F1, F1 per class, the confusion matrix and the number of invalid answers.

```sh
conda activate vllm
vllm serve Qwen/Qwen2.5-VL-3B-Instruct --max-model-len 4096 --gpu-memory-utilization 0.85 \
    --mm-processor-kwargs '{"max_pixels": 235200}'

# in a second shell
python scripts/eval.py --manifest splits/4class/test.jsonl --images temp/4_class \
    --prompt prompts/view_definition.txt --out results/Qwen_Qwen2.5-VL-3B-Instruct__4class_test
```

- **Target image size: 640×360, about 300 image tokens.** The model reads an image as a grid of small square tiles, one token per tile, so the image size sets most of the cost of a request. A full 1920×1080 frame is ~2,700 image tokens. We aim for 640×360 instead, for three reasons:
  - **The task needs only the layout of the frame:** how big the players look and how much of the pitch is visible. That is still clear at 640×360; fine detail is not needed. (The adapter later reached 0.943 macro-F1 at this size.)
  - **Serving stays cheap:** a request is ~460 tokens instead of ~2,900, so about 125 requests fit in the KV cache at once instead of about 20.
  - **Training fits on the 12 GB card.**

  The B6 resolution test checks this choice against smaller and larger images.
- **How `max_pixels` 235200 gets there.** It is an upper limit, not a size: 235,200 pixels is room for 300 tiles, the budget of a 640×360 frame. The frame is shrunk until it fits under the limit, to about 647×364, which is 640×360 in shape and size. Then each side is rounded down to a whole number of tiles, so the result can never exceed the limit: the width becomes 644 and the height 336, because 364 was just short of one more tile row. Our frames end up at 644×336, which is 276 image tokens and slightly wider than 16:9.
- **How we know the tokens per image.** It comes from the model's own `preprocessor_config.json`: `patch_size` 14 and `merge_size` 2. The vision encoder cuts the image into 14×14-pixel patches and merges each 2×2 group into one token, **so one token covers a 28×28-pixel tile**. After the resize, tokens = (height / 28) × (width / 28). 

  | frame | `max_pixels` | resized to | image tokens |
  |---|--:|--:|--:|
  | 1920×1080 | 235,200 | 644×336 | 276 |
  | 640×360 | 235,200 | 644×364 | 299 |

- **Why not resize it myself using openCV?** Because it saves me the effort of calculating the size that fits in the prompt (and GPU memory) capacity when batched... so we can care just about vLLM.
- With the default `--gpu-memory-utilization` (0.9), the server ran out of GPU memory at start-up and 0.85 works.
- The weights take ~7.2 GiB. At `--gpu-memory-utilization` 0.85, vLLM has 1.97 GiB left for the KV cache: 57,424 tokens at 36 KiB per token. The model's default context (128,000 tokens) would not fit, so we set `--max-model-len` 4096

### Zero-shot 3B (the baseline)

| macro-F1 | 95% interval (by clip) | accuracy | invalid answers |
|--:|--:|--:|--:|
| **0.722** | 0.671 – 0.772 | 0.727 | 0 / 300 |

> Note on the "95% interval"
> It is a range around macro-F1 that shows how much the score would change if the test was done on a different sample of clips. The current macro-F1 is one number from one sample of 284 clips. If we had drawn a different 284 clips, we'd get somewhat different score. **This interval tells how much of a wobble to expect (analogous to roughly ±2 standard errors of the score instead to variance). A score of 0.45 with a 95% interval of 0.30 to 0.60 means the true score is plausibly anywhere in that range.** This is how it is done: we repeat the sampling and scoring 1000 times (`--bootstrap`) and after sorting these 1000 scores, the 2.5th and 97.5th percentile are the interval's ends so the middle 95% is between them. A narrow interval means the score is stable and doesn't depend on which clips ended up in test set; a wide interval means the opposite.

| class | images | clips | precision | recall | F1 |
|---|--:|--:|--:|--:|--:|
| gameplay_focus | 100 | 90 | 0.56 | 0.95 | 0.71 |
| gameplay_wide | 100 | 96 | 0.88 | 0.44 | 0.59 |
| player_focus | 100 | 100 | 0.98 | 0.79 | 0.87 |

Confusion matrix (rows: true label, columns: answer):

| true \ answer | gameplay_focus | gameplay_wide | player_focus |
|---|--:|--:|--:|
| gameplay_focus | 95 | 3 | 2 |
| gameplay_wide | 56 | 44 | · |
| player_focus | 18 | 3 | 79 |

The 3B answers `gameplay_focus` too often: 169 times, for 100 Focus frames. Most of its mistakes are Wide frames called Focus. Outside match A (the held-out match that gives half of each test class), 49 of the 50 Wide frames come from one source, and it gets 6 of them right. These frames come from the main high camera but are zoomed in further than the wide shots of match A, so the players look bigger. I label them Wide; the model reads them as Focus.

So the bar for the adapter is 0.722 macro-F1 on this test set, with most of the room in Wide vs Focus.

## Training environment for LoRA

A separate env on Python 3.12, because the vLLM env runs Python 3.14. The versions are pinned in [requirements-train.txt](requirements-train.txt): torch 2.15.0 (CUDA 13.2), transformers 5.27.0, peft 0.22.0, trl 1.20.0.

```sh
conda create -n vlm-train python=3.12 -y && conda activate vlm-train
pip install -r requirements-train.txt
# one LoRA training step on one frame: checks the env and the GPU memory
python scripts/check_train_env.py --image <any frame.jpg> --answer <its label>
```

## Notes on LoRA
It would be right to quote the authors of LoRA here:
> We take inspiration from Li et al. (2018a); Aghajanyan et al. (2020) which show that the learned over-parametrized models in fact reside on a low intrinsic dimension. We hypothesize that the change in weights during model adaptation also has a low “intrinsic rank”, leading to our proposed Low-Rank Adaptation (LoRA) approach.

For simplicity, I'll use Parameter-Efficient fine-tuning (PEFT) for our LoRA. Referring to [HuggingFace for this](https://huggingface.co/docs/peft/main/en/conceptual_guides/lora). The model definition is what needs to locked first.
```py
model = get_peft_model(model, LoraConfig(r=args.rank,
             lora_alpha=args.alpha, 
             lora_dropout=args.dropout,
             target_modules=LM_TARGETS, 
             task_type="CAUSAL_LM")
            )
```
- the **rank** is kept as 16 (the common default). [This HF page](https://huggingface.co/docs/peft/en/package_reference/lora) says: "A higher rank means the model has more parameters to train, but it also means the model has more learning capacity." Our problem consists of three classes, so we don't need a high-rank. Btw parameters grow in step with rank: about 15M at rank 8, 30M at 16, 60M at 32 ...
- **Alpha** scales the correction by (alpha / rank). I will stick to the practice of setting is as 2xrank.
- **LM_TARGETS** is to pick trainable layers. It uses the pattern `.*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$`. 


| piece | its purpose |
|-|-|
| `.*language_model.*` | we pick only the layers in  `language_model` and not the vision tower (`model.visual...`) |
|`\.` | a literal dot just before the layer's own name (e.g `.q_proj`). Without this, we would also allow layers that merely ends in those letters such as `kv_q_proj` |
| `(q_proj\|…\|down_proj)` | specifies the layers we wanna train - 4 in attention (`q`,`k`,`v`,`o`) and 3 in the MLP (`gate`,`up`,`down`) |
| `$` | it makes the pattern match the layer itself, not anything nested inside it. |

LoRA is added to 7 linear layers (q, k, v, o, gate, up, down) in each of the 36 language-model blocks. **That is 29.9M trainable parameters, 0.79% of the model's 3.78B**. The pattern filters for these layers in those blocks:
| layer | weight shape (out × in) |
|---|---|
| `model.language_model.layers.0.self_attn.q_proj` | 2048 × 2048 |
| `model.language_model.layers.0.self_attn.k_proj` | 256 × 2048 |
| `model.language_model.layers.0.self_attn.v_proj` | 256 × 2048 |
| `model.language_model.layers.0.self_attn.o_proj` | 2048 × 2048 |
| `model.language_model.layers.0.mlp.gate_proj` | 11008 × 2048 |
| `model.language_model.layers.0.mlp.up_proj` | 11008 × 2048 |
| `model.language_model.layers.0.mlp.down_proj` | 2048 × 11008 |

That is 7 layers x 36 = 252 weight matrices. 
- We are not training 
    - the vision tower and its MLP layers.
    - the merger (`model.visual.merger`) that turns vision output into tokens. Dont confuse with the "merging the adapter", which is unrelated to this.
    - the token embeddings and `lm_head`
    - all normalization layers.

Other variants of LoRA I found interesting were QLoRA, rsLORA and DoRA but the vanilla version suffices here.

## Training the adapter

```sh
conda activate vlm-train
python scripts/train_lora.py --name r16_e1 --wandb
```

- The `collator` turns training rows (image path + label) into tensors. Trainer calls it every batch (as batch=1, a single frame is called). 
```sh
<|im_start|>system     You are a helpful assistant. <|im_end|>      ignored
<|im_start|>user       [276 image tokens] the prompt <|im_end|>     ignored
<|im_start|>assistant                                               ignored
gameplay_wide <|im_end|>                                            scored
```
 - The prompt part is built once with the model's chat template. For each row, the correct label and `<|im_end|>` are added as the assistant's reply. It also shrinks the image after loadingand turns the text and image into token ids. 
 - The `+3` in `start = int((ids == self.im_start).nonzero()[-1]) + 3` skips the three tokens that open the reply i.e. <|im_start|>, assistant and a newline. 
 - When compared to typical CV training pipelines, it fills the shoes of DataLoader's `collate_fn`.

[train_lora.py](scripts/train_lora.py) trains on all 7,326 train frames. Each example is a frame, the prompt and the frame's label as the answer. It is laid out exactly like an eval request, with the same chat template and the same image size (`max_pixels` 235200, 276 image tokens). The loss is on the answer tokens only.

The optimizer steps are explained here:
```sh
frames per weight update = batch × grad_accum = 1 × 16  = 16
steps per epoch          = ceil(7,326 / 16)            = 458
total steps              = ceil(458 × epochs)          = 458   (or --max-steps, if set)
```

During training, the script scores a fixed sample of 300 val frames (100 per class, spread over clips). It answers greedily and parses the answer with eval.py's strict rules. This runs once before training (the zero-shot score, from the same code) and then every 114 steps. The adapter with the best val macro-F1 is kept (instead of using the loss as the metric).

| step | val macro-F1 | Focus F1 | Wide F1 | Player F1 |
|--:|--:|--:|--:|--:|
| 0 (zero-shot) | 0.591 | 0.60 | 0.36 | 0.82 |
| 114 | 0.894 | 0.83 | 0.94 | 0.91 |
| 228 | 0.912 | 0.86 | 0.96 | 0.91 |
| **342 (kept)** | **0.923** | 0.88 | 0.96 | 0.92 |
| 458 (end) | 0.915 | 0.87 | 0.96 | 0.92 |

The training loss fell from 0.12 to about 0.02 by step 100 and stayed there. Most of the gain came in the first quarter of the epoch.

### Test: the adapter against zero-shot

vLLM serves the base model with the adapter on top, and eval.py asks for the adapter by name: (**Observe the syntax**)

```sh
conda activate vllm
vllm serve Qwen/Qwen2.5-VL-3B-Instruct --max-model-len 4096 --gpu-memory-utilization 0.85 \
    --mm-processor-kwargs '{"max_pixels": 235200}' \
    --enable-lora --max-lora-rank 16 --max-num-seqs 32 --lora-modules r16_e1=runs/r16_e1/adapter

# in a second shell
python scripts/eval.py --manifest splits/4class/test.jsonl --images temp/4_class \
    --prompt prompts/view_definition.txt --model r16_e1 --out results/r16_e1__4class_test
```

| model | macro-F1 | 95% interval (by clip) | accuracy | invalid answers |
|---|--:|--:|--:|--:|
| 3B zero-shot | 0.722 | 0.671 – 0.772 | 0.727 | 0 / 300 |
| 3B + LoRA (r16_e1) | **0.943** | 0.915 – 0.970 | 0.943 | 0 / 300 |

| class | precision | recall | F1 (zero-shot → LoRA) |
|---|--:|--:|--:|
| gameplay_focus | 0.90 | 0.94 | 0.71 → 0.92 |
| gameplay_wide | 0.99 | 0.98 | 0.59 → 0.98 |
| player_focus | 0.94 | 0.91 | 0.87 → 0.92 |

Confusion matrix of the adapter (rows: true label, columns: answer):

| true \ answer | gameplay_focus | gameplay_wide | player_focus |
|---|--:|--:|--:|
| gameplay_focus | 94 | 1 | 5 |
| gameplay_wide | 1 | 98 | 1 |
| player_focus | 9 | · | 91 |

Split by source:

| test part | frames | zero-shot macro-F1 | LoRA macro-F1 |
|---|--:|--:|--:|
| match A | 150 | 0.829 | 0.940 |
| other sources | 150 | 0.572 | 0.947 |

### Findings

- **The gain is real.** The two 95% intervals do not overlap: 0.671 – 0.772 against 0.915 – 0.970.
- **The adapter learned the camera view, not only the source.** Match A is unseen in training and has all three classes, and it still rose from 0.829 to 0.940. Every other test source improved or stayed the same.
- **One gain is less clean.** The source of the zoomed-in Wide frames went from 9 to 52 of its 53 test frames correct. But in train, the frames from this source are almost all Wide, so part of this may be the adapter recognising the source rather than the view.
- **What is left is Player vs Focus.** 9 Player frames were answered Focus, and 5 Focus frames were answered Player. Wide is almost solved (1 error each way).
- **Val overstates the gain.** Zero-shot scored lower on val (0.591) than on test (0.722), and the val gain (+0.33) is bigger than the test gain (+0.22).

### Notes

- The script uses the plain transformers `Trainer`, not TRL's `SFTTrainer`. It builds the batches and the loss mask itself, so `SFTTrainer` would add nothing.
- **vLLM loads the adapter as it is: no merge is needed to evaluate it.**
- With an adapter loaded, the server ran out of GPU memory at start-up until `--max-num-seqs 32` was added, which lowers the number of requests it prepares for at once (eval sends 16). It does not change the answers.
- Each adapter is 120 MB: the LoRA weights are saved in float32.

Two steps follow training, so that the tuned model can be served without `--enable-lora`, and in less memory.

## Merging and quantising the adapter

1. **Merge** the adapter into the bf16 base model. Each adapted weight becomes W + (alpha / rank) · B · A, stored in bf16 like the rest. Before saving, [merge_adapter.py](scripts/merge_adapter.py) compares the base model with the-adapter-on-top against the merged model, on 60 val frames.
2. **Quantise the language model to FP8** with llm-compressor's `FP8_DYNAMIC` scheme ([quantize_fp8.py](scripts/quantize_fp8.py)). The weights of the language model's 252 linear layers, the LoRA layers we trained, are stored in FP8. vLLM converts the activations to FP8 on the fly. Actually an FP8 matrix multiply needs both its inputs in FP8: the layer's weights and the activations. FP8 can only represent values up to [-448, +448]. Similar to standardisation, we first normalize the activations to [0.0, 1.0]. i.e (x / MAX_VALUE)*448 where `448 / MAX_VALUE` is the scale. `FP8_DYNAMIC` takes each token's activation vector, finds its largest value and sets the MAX_VALUE. So the scale is worked out fresh for each token.
The vision tower stays in bf16, as in Qwen's own AWQ checkpoint. So does `lm_head`, which shares its weights with the token embeddings.

```sh
conda activate vlm-train
python scripts/merge_adapter.py --adapter runs/r16_e1/adapter --out runs/r16_e1/merged

# llm-compressor gets its own env, so the vLLM training stayz untouched
conda create -n quant python=3.12 -y && conda activate quant && pip install llmcompressor   # 0.15.0
python scripts/quantize_fp8.py --model runs/r16_e1/merged --out runs/r16_e1/merged-fp8

conda activate vllm
vllm serve runs/r16_e1/merged-fp8 --served-model-name r16_e1_fp8 --max-model-len 4096 \
    --gpu-memory-utilization 0.85 --mm-processor-kwargs '{"max_pixels": 235200}'

python scripts/eval.py --manifest splits/4class/test.jsonl --images temp/4_class \
    --prompt prompts/view_definition.txt --model r16_e1_fp8 --out results/r16_e1_fp8__4class_test
```

The merged bf16 model is served and scored the same way, see here `runs/r16_e1/merged`.

### Results

| model | macro-F1 | 95% interval (by clip) | Focus F1 | Wide F1 | Player F1 | weights in GPU memory | KV cache |
|---|--:|--:|--:|--:|--:|--:|--:|
| 3B + adapter | 0.943 | 0.915 – 0.970 | 0.92 | 0.98 | 0.92 | 7.21 GiB | 60,448 tokens* |
| merged, bf16 | 0.943 | 0.916 – 0.970 | 0.92 | 0.98 | 0.92 | 7.16 GiB | 57,472 tokens |
| merged, language model in FP8 | **0.937** | 0.908 – 0.963 | 0.91 | 0.98 | 0.91 | **4.60 GiB** | **129,968 tokens** |

All three gave 0 invalid answers out of 300. The weights column is vLLM's `Model loading took` line. All three servers ran at `--gpu-memory-utilization` 0.85.

\* The adapter's server ran with `--max-num-seqs 32` (see the notes above) and the other two with vLLM's default, so its KV cache size is not comparable with theirs.

### Findings

- **Merging changes nothing measurable.** The test score is 0.943 either way, and only 2 of 300 answers changed, one in each direction. Storing W + (alpha / rank) · B · A in bf16 rounds it, so a frame close to the boundary can flip. In the merge script's own check, 1 of 60 val frames did (a Wide frame became Focus).
- **FP8 costs nothing measurable either.** The drop of 0.007 is within noise: the interval includes 0. Wide is unchanged; the few lost frames are Player vs Focus, the confusion that was already left.
- **The memory saving is close to the plan's prediction:** ~4.7 GB predicted, 4.60 GiB (4.94 GB) measured. The weights shrank by 2.56 GiB. At the same `--gpu-memory-utilization`, the KV cache grew from 57,472 to 129,968 tokens (2.3×): about 280 requests of 460 tokens at once instead of about 125.
- **vLLM ran the FP8 layers on the FP8 tensor cores.** The log names `CutlassFP8ScaledMMLinearKernel` for `CompressedTensorsW8A8Fp8`: on this Ada GPU, that is the native FP8 kernel, not Marlin. Speed is measured in B6.

### Notes

- The merge check does not stop on a changed answer, since bf16 rounding can cause one; the test eval decides. It stops if LoRA weights are left, if a weight is not in bf16, or if an answer is not a class name. The changed frames are saved in `merge_check.json`.
- In the `quant` env, transformers cannot save the Qwen processor without torchvision. So the script copies the processor and tokenizer files from the merged model unchanged.
- On disk, the merged model takes 7.1 GB and the FP8 model 4.5 GB.
