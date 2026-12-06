#!/usr/bin/env python3
"""Split the clip folders of each class into train / val / test.

Each clip folder is one unit: all of its frames go to one split. Clips are never
joined, not across classes and not with other clips of the same video.

For each class, the clip folders are shuffled (--seed), then --frac of them go to
test, --frac go to val, and the rest go to train. A class with 3 or more clips has
at least one clip in each split.

Frames in one clip are near-duplicates. So each split takes --n-train / --n-val /
--n-test frames per class, spread evenly across its clips and evenly in time
inside each clip. Use 0 to take every frame.

The label is the class folder that the clip is in now. "path" in the manifests
comes from clips.csv, so it points into the original Kaggle layout
(EventClasses/<old class>/<file>.jpg) and works with a plain Kaggle download.

Output (in --out):  train.jsonl, val.jsonl, test.jsonl   {"path", "task", "label", "clip"}
                    counts.md                            frames and clips per class and split
With --link-dir:    <dir>/<split>/<class>/<clip>/        hard links, to look at

Example:
    python scripts/split_by_clip.py --clips temp/Dataset/EventClips --out splits \
        --link-dir temp/Dataset/EventSplits
"""
import argparse
import collections
import csv
import json
import os
import random
import sys
from pathlib import Path

SPLITS = ("train", "val", "test")


def spread(clips: list[list[dict]], quota: int) -> list[dict]:
    """Take `quota` items spread evenly over clips, and evenly in time inside each clip."""
    if quota <= 0:
        return [it for clip in clips for it in clip]
    out, left, k = [], quota, len(clips)
    for clip in sorted(clips, key=len):
        t = min(len(clip), left // k)
        left -= t
        k -= 1
        if t == 1:
            out.append(clip[len(clip) // 2])
        elif t > 1:
            step = (len(clip) - 1) / (t - 1)
            out += [clip[int(j * step + 0.5)] for j in range(t)]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips", type=Path, required=True, help="tree from organize_clips.py: <class>/<clip>/*.jpg")
    ap.add_argument("--out", type=Path, required=True, help="folder for the manifests")
    ap.add_argument("--task", default="event")
    ap.add_argument("--frac", type=float, default=0.15, help="share of each class's clips for val, and for test")
    ap.add_argument("--n-train", type=int, default=300, help="frames per class (0 = all)")
    ap.add_argument("--n-val", type=int, default=50)
    ap.add_argument("--n-test", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--link-dir", type=Path, help="also build <dir>/<split>/<class>/<clip>/ with hard links")
    args = ap.parse_args()
    if args.link_dir and args.link_dir.exists():
        sys.exit(f"{args.link_dir} exists. Remove it or use another --link-dir.")

    with open(args.clips / "clips.csv") as fh:
        src_dir = {r["clip"]: r["src_dir"] for r in csv.DictReader(fh)}

    # class -> list of clips; each clip is a list of frames in time order.
    by_class: dict[str, list[list[dict]]] = collections.defaultdict(list)
    for cls_dir in sorted(p for p in args.clips.iterdir() if p.is_dir()):
        for clip_dir in sorted(p for p in cls_dir.iterdir() if p.is_dir()):
            if clip_dir.name not in src_dir:
                sys.exit(f"{clip_dir} is not in clips.csv. Keep the clip folder names from organize_clips.py.")
            frames = [{"path": f"{src_dir[clip_dir.name]}/{f.name}", "label": cls_dir.name,
                       "clip": clip_dir.name, "_local": f}
                      for f in sorted(clip_dir.glob("*.jp*g"))]
            if frames:
                by_class[cls_dir.name].append(frames)

    # Split the clips of each class.
    quota = {"train": args.n_train, "val": args.n_val, "test": args.n_test}
    chosen = {s: [] for s in SPLITS}
    clips_in = {}  # (split, class) -> number of clips
    for cls, clips in sorted(by_class.items()):
        clips = sorted(clips, key=lambda c: c[0]["clip"])
        random.Random(f"{args.seed}-{cls}").shuffle(clips)
        n = len(clips)
        k = max(1, round(args.frac * n)) if n >= 3 else 0
        parts = {"test": clips[:k], "val": clips[k:2 * k], "train": clips[2 * k:]}
        if n < 3:
            print(f"WARNING: {cls} has only {n} clip(s); all go to train.")
        for s in SPLITS:
            clips_in[s, cls] = len(parts[s])
            chosen[s] += spread(parts[s], quota[s])

    # Write manifests, then read them back and prove no clip is in two splits.
    args.out.mkdir(parents=True, exist_ok=True)
    for s in SPLITS:
        with open(args.out / f"{s}.jsonl", "w") as fh:
            for it in sorted(chosen[s], key=lambda it: (it["label"], it["path"])):
                rec = {"path": it["path"], "task": args.task, "label": it["label"], "clip": it["clip"]}
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    back = {s: [json.loads(line) for line in open(args.out / f"{s}.jsonl")] for s in SPLITS}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        for key in ("clip", "path"):
            shared = {r[key] for r in back[a]} & {r[key] for r in back[b]}
            assert not shared, f"{key}s in both {a} and {b}: {sorted(shared)[:5]}"
    print("OK: no clip and no file is in two splits.")

    # Counts.
    lines = [
        f"unit=clip  frac={args.frac}  seed={args.seed}  quota={args.n_train}/{args.n_val}/{args.n_test} (0 = all)",
        "",
        "| class | clips | available | train (clips) | val (clips) | test (clips) |",
        "|---|--:|--:|--:|--:|--:|",
    ]
    tot = collections.Counter()
    for cls, clips in sorted(by_class.items()):
        cells = []
        for s in SPLITS:
            n = sum(r["label"] == cls for r in back[s])
            tot[s] += n
            cells.append(f"{n} ({clips_in[s, cls]})")
        lines.append(f"| {cls} | {len(clips)} | {sum(map(len, clips))} | " + " | ".join(cells) + " |")
    n_all = sum(len(c) for clips in by_class.values() for c in clips)
    n_clips = sum(map(len, by_class.values()))
    lines.append(f"| **total** | {n_clips} | {n_all} | " + " | ".join(str(tot[s]) for s in SPLITS) + " |")
    (args.out / "counts.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    if args.link_dir:
        for s in SPLITS:
            for it in chosen[s]:
                d = args.link_dir / s / it["label"] / it["clip"]
                d.mkdir(parents=True, exist_ok=True)
                os.link(it["_local"], d / it["_local"].name)
        print(f"Linked the chosen frames under {args.link_dir}/<split>/<class>/<clip>/")


if __name__ == "__main__":
    main()
