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

The frames are mostly 1920×1080 (some 1280×720). The images are not in this repo; the manifests in [splits/4class/](splits/4class/) list them.

```sh
python scripts/split_4class.py   # temp/4_class -> splits/4class/{train,val,test}.jsonl, counts.md
```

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

- `max_pixels` 235200 scales a 1920×1080 frame down to 644×336, which is 276 image tokens. Without it, the frame becomes ~2,700 image tokens.
- With the default `--gpu-memory-utilization` (0.9), the server ran out of GPU memory at start-up and 0.85 works.
- The weights take ~7.1GiB VRAM, leaving us with ~4.4GiB. Recently we found that the model's memory per token=36KiB, so allowing us 4.4*(1024*1024)/36 = 128,000 tokens.

### Zero-shot 3B (the baseline)

| macro-F1 | 95% interval (by clip) | accuracy | invalid answers |
|--:|--:|--:|--:|
| **0.722** | 0.671 – 0.772 | 0.727 | 0 / 300 |

> Note on the "95% interval"
> It is a range around macro-F1 that shows how much the score would change if the test was done on a different sample of clips. The current macro-F1 is one number from one sample of 284 clips. If we had drawn a different 284 clips, we'd get somewhat different score. **This interval tells how much of a wobble to expect (analogous to variance?). A score of 0.45 with a 95% interval of 0.30 to 0.60 means the true score is plausibly anywhere in that range.** This is how it is done: we repeat the sampling and scoring 1000 times (`--bootstrap`) and after sorting these 1000 scores, the 2.5th and 97.5th percentile are the interval's ends so the middle 95% is between them. A narrow interval means the score is stable and doesn't depend on which clips ended up in test set; a wide interval means the opposite.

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

The 3B answers `gameplay_focus` too often: 169 times, for 100 Focus frames. Most of its mistakes are Wide frames called Focus. Outside match A, 49 of the 50 Wide frames come from one source, and it gets 6 of them right. These frames come from the main high camera but are zoomed in further than the wide shots of match A, so the players look bigger. I label them Wide; the model reads them as Focus.

So the bar for the adapter is 0.722 macro-F1 on this test set, with most of the room in Wide vs Focus.

## Training environment for LoRA

A separate env on Python 3.12, because the vLLM env runs Python 3.14. The versions are pinned in [requirements-train.txt](requirements-train.txt): torch 2.15.0 (CUDA 13.2), transformers 5.27.0, peft 0.22.0, trl 1.20.0.

```sh
conda create -n vlm-train python=3.12 -y && conda activate vlm-train
pip install -r requirements-train.txt
# one LoRA training step on one frame: checks the env and the GPU memory
python scripts/check_train_env.py --image <any frame.jpg> --answer <its label>
```