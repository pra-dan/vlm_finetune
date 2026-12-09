An attempt to create a LoRA adapter for `Qwen/Qwen2.5-VL-3B-Instruct` that classifies soccer broadcast frames. Trying to answer:

> Can one 3B VLM call replace a dedicated scene classifier, and what does it cost to serve?

## Data
A comprehensive dataset of soccer event images for advancing automatic
recognition systems* (Data in Brief vol. 60, 2025, doi:10.1016/j.dib.2025.111518; open copy:
PMC11999477). It has 640×360 JPGs from ~45–50 YouTube matches, with two sets ([Kaggle link](https://www.kaggle.com/datasets/005581f2d144a3d7e11deba40f56b8c4c1efd7c8529865ba2c290369428322e1)):

- Set 1: **view:** Long · Medium · Shorter · Outer
- Set 2: **event:** Goal · Player celebration · Plenty stock (sic: read the paper's definition) · Goal attempt · Free kick · Corner · Red card · Offside · Yellow card · Spectator

I used Set 2. After manually reviewing them and preparing the splits using the scrips
```sh
cd /home/prashant/Documents/vlm_finetune
python scripts/organize_clips.py --src temp/Dataset/EventClasses --out temp/Dataset/EventClips
# … review EventClips …
python scripts/split_by_clip.py --clips temp/Dataset/EventClips --out splits \
    --link-dir temp/Dataset/EventSplits
```
This is the ready-to-use data:

| class | clips | available | train (clips) | val (clips) | test (clips) |
|---|--:|--:|--:|--:|--:|
| corner | 52 | 2602 | 300 (36) | 50 (8) | 40 (8) |
| freekick | 50 | 3039 | 300 (34) | 50 (8) | 40 (8) |
| gattempts | 32 | 2748 | 300 (22) | 50 (5) | 40 (5) |
| goal | 182 | 10510 | 300 (128) | 50 (27) | 40 (27) |
| offside | 16 | 1196 | 300 (12) | 50 (2) | 40 (2) |
| penalty | 37 | 3280 | 300 (25) | 50 (6) | 40 (6) |
| redcard | 44 | 1526 | 300 (30) | 50 (7) | 40 (7) |
| spectator | 14 | 841 | 300 (10) | 50 (2) | 40 (2) |
| yellowcard | 27 | 870 | 300 (19) | 50 (4) | 40 (4) |
| **total** | 454 | 26612 | 2700 | 450 | 360 |

Next, I need to refine the dataset as each input sample is multiple frames of a clip while the GT and prediction is to be a single class label. So what about the frames that dont belong to any of the nine classes? I use [this script](scripts/check_labels.py) to manually check label all frames in test set. The plan is to mark each image as "y" (yes), "n" or "u" (unsure). 
Then we keep the "y" images, use a corrected label for "n" images and leave out the "u" images.

```sh
python scripts/check_labels.py
# test.jsonl -> test_verified.jsonl
```

| label | checked | correct (y) | fixed (n) | dropped (u) | wrong or unsure (test-set label-noise rate) |
|---|--:|--:|--:|--:|--:|
| corner | 40 | 24 | 1 | 15 | 40% |
| freekick | 40 | 28 | 1 | 11 | 30% |
| gattempts | 40 | 24 | 1 | 15 | 40% |
| goal | 40 | 15 | 9 | 16 | 62% |
| offside | 40 | 40 | 0 | 0 | 0% |
| penalty | 40 | 31 | 6 | 3 | 22% |
| redcard | 40 | 35 | 0 | 5 | 12% |
| spectator | 40 | 40 | 0 | 0 | 0% |
| yellowcard | 40 | 36 | 0 | 4 | 10% |
| **total** | 360 | 273 | 18 | 69 | 24% |

### Eval
We infer the model on test set save raw and final one-word answer. This script also prints the macro-F1, F1 per class, the confusion matrix and the number of invalid answers. 

```sh
cd /home/prashant/Documents/vlm_finetune

# smoke test: 10 val images, to check only that the pipeline works
vllm serve Qwen/Qwen2.5-VL-3B-Instruct --max-model-len 4096 

python scripts/eval.py --manifest splits/val.jsonl --limit 10 --out results/smoke

# the verified test set (the default manifest)
python scripts/eval.py
```

#### Eval results:

| macro-F1 | 95% interval (by clip) | accuracy | invalid answers |
|--:|--:|--:|--:|
| **0.477** | 0.379 – 0.528 | 0.570 | 0 / 291 |

> Note on the "95% interval"
> It is a range around macro-F1 that shows how much the score would change if the test was done on a different sample of clips. The current macro-F1 is one number from one sample of 58 clips. If we had drawn a different 58 clips, we'd get somewhat different score. **This interval tells how much of a wobble to expect (analogous to variance?). A score of 0.45 with a 95% interval of 0.30 to 0.60 means the true score is plausibly anywhere in that range.** This is how it is done: we repeat the sampling and scoring 1000 times (`--bootstrap`) and after sorting these 1000 scores, the 2.5th and 97.5th percentile are the interval's ends so the middle 95% is between them. A narrow interval means the score is stable and doesn't depend on which clips ended up in test set; a wide interval means the opposite.

| class | images | clips | precision | recall | F1 |
|---|--:|--:|--:|--:|--:|
| corner | 24 | 6 | 1.00 | 0.12 | 0.22 |
| freekick | 28 | 7 | 0.00 | 0.00 | 0.00 |
| gattempts | 39 | 17 | 0.31 | 0.92 | 0.46 |
| goal | 18 | 15 | 0.16 | 0.33 | 0.22 |
| offside | 40 | 2 | 1.00 | 0.82 | 0.90 |
| penalty | 31 | 5 | 0.00 | 0.00 | 0.00 |
| redcard | 35 | 7 | 1.00 | 0.71 | 0.83 |
| spectator | 40 | 2 | 1.00 | 0.70 | 0.82 |
| yellowcard | 36 | 4 | 0.73 | 0.97 | 0.83 |

#### Confusion matrix (rows: true label, columns: answer):

| true \ answer | corner | freekick | gattempts | goal | offside | penalty | redcard | spectator | yellowcard | <invalid> |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| corner | 3 | · | 18 | 3 | · | · | · | · | · |
| freekick | · | · | 15 | 13 | · | · | · | · | · |
| gattempts | · | · | 36 | 3 | · | · | · | · | · |
| goal | · | · | 12 | 6 | · | · | · | · | · |
| offside | · | · | 2 | · | 33 | · | · | · | 5 |
| penalty | · | · | 26 | 5 | · | · | · | · | · |
| redcard | · | · | 2 | · | · | · | 25 | · | 8 |
| spectator | · | · | 5 | 7 | · | · | · | 28 | · |
| yellowcard | · | · | 1 | · | · | · | · | · | 35 |