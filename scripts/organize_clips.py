#!/usr/bin/env python3
"""Put the frames of each clip in their own folder.

Kaggle layout (flat):  EventClasses/<class>/<video title> <frame>.jpg
Output layout:         <out>/<class>/<video_slug>__f<start>-<end>/<same file name>.jpg

A *clip* is a run of consecutive frame numbers from one video with one label.
A clip stops where the frame number jumps or the label changes.

The source files do not change. The output holds hard links by default, so it
uses no extra disk space. If you delete a file in the output, the original stays.

<out>/clips.csv lists every clip. split_by_group.py reads it to make groups, so
when you delete clip folders during review, the groups stay the same.

Example:
    python scripts/organize_clips.py \
        --src temp/Dataset/EventClasses --out temp/Dataset/EventClips
"""
import argparse
import collections
import csv
import os
import re
import shutil
import sys
from pathlib import Path

NAME_RE = re.compile(r"^(?P<video>.+?)\s+(?P<frame>\d+)\.jpe?g$", re.IGNORECASE)


def slug(title: str) -> str:
    """'Spain v Russia - 2018 FIFA World Cup Russia™ - Match 51' -> 'Spain_v_Russia_2018_..._Match_51'"""
    return re.sub(r"[^A-Za-z0-9]+", "_", title).strip("_")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True, help="flat class folders, e.g. temp/Dataset/EventClasses")
    ap.add_argument("--out", type=Path, required=True, help="new folder for the clip tree (must not exist)")
    ap.add_argument("--mode", choices=["hardlink", "symlink", "copy"], default="hardlink")
    args = ap.parse_args()

    src = args.src.resolve()
    if args.out.exists():
        sys.exit(f"{args.out} exists. Remove it or use another --out.")

    # 1. Read every file name: video -> frame -> (class, file name)
    frames: dict[str, dict[int, tuple[str, str]]] = collections.defaultdict(dict)
    skipped = []
    for cls_dir in sorted(p for p in src.iterdir() if p.is_dir()):
        for f in sorted(cls_dir.iterdir()):
            m = NAME_RE.match(f.name)
            if not (f.is_file() and m):
                skipped.append(f)
                continue
            video, n = m["video"], int(m["frame"])
            if n in frames[video]:
                sys.exit(f"Frame {n} of {video!r} is in two places: {frames[video][n]} and {cls_dir.name}/{f.name}")
            frames[video][n] = (cls_dir.name, f.name)

    slugs: dict[str, str] = {}
    for video in frames:
        s = slug(video)
        if s in slugs:
            sys.exit(f"Two videos give the same folder name {s!r}: {slugs[s]!r} and {video!r}")
        slugs[s] = video
    slug_of = {v: s for s, v in slugs.items()}

    # 2. Cut each video into clips: same label, consecutive frame numbers.
    clips = []
    for video in sorted(frames):
        cur = None
        for n in sorted(frames[video]):
            cls, fname = frames[video][n]
            if cur and cls == cur["class"] and n == cur["end"] + 1:
                cur["end"] = n
                cur["files"].append(fname)
            else:
                cur = {"video": video, "class": cls, "start": n, "end": n, "files": [fname]}
                clips.append(cur)
    for c in clips:
        c["clip"] = f"{slug_of[c['video']]}__f{c['start']:06d}-{c['end']:06d}"

    # 3. Write the tree and the inventory.
    put = {"hardlink": os.link, "symlink": os.symlink, "copy": shutil.copy2}[args.mode]
    for c in clips:
        d = args.out / c["class"] / c["clip"]
        d.mkdir(parents=True)
        for fname in c["files"]:
            put(src / c["class"] / fname, d / fname)

    with open(args.out / "clips.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["clip", "class", "video", "start", "end", "n_frames", "src_dir"])
        for c in clips:
            w.writerow([c["clip"], c["class"], c["video"], c["start"], c["end"], len(c["files"]),
                        f"{src.name}/{c['class']}"])

    # 4. Summary.
    per = collections.defaultdict(lambda: [0, 0, set()])
    for c in clips:
        p = per[c["class"]]
        p[0] += len(c["files"])
        p[1] += 1
        p[2].add(c["video"])
    print(f"{'class':20s} {'frames':>7s} {'clips':>6s} {'videos':>7s}")
    for cls in sorted(per):
        f, n, v = per[cls]
        print(f"{cls:20s} {f:7d} {n:6d} {len(v):7d}")
    print(f"{'TOTAL':20s} {sum(p[0] for p in per.values()):7d} {len(clips):6d} {len(frames):7d}")
    if skipped:
        print(f"\nSkipped {len(skipped)} files with an unknown name, e.g. {skipped[0]}")
    print(f"\nWrote {args.out}/<class>/<clip>/ and {args.out}/clips.csv ({args.mode})")


if __name__ == "__main__":
    main()
