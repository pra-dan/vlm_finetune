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

