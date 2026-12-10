#!/usr/bin/env python3
"""Compare two eval runs on the same manifest, and test a model as a label-noise filter (B3).

Reads only the predictions.jsonl files that eval.py wrote. It does not call a server.

Prints:
  - the macro-F1 difference B - A, with a 95% interval from resampling whole clips.
    Both models are scored on the same resampled clips (a paired comparison), so the
    interval is narrower than comparing the two separate intervals.
  - how many frames each model gets right, and each model's most common answers
  - accuracy on frames from --source clips (the "All 169 Goals" compilation, which shows
    a goal-scorer caption on every frame) against all other frames
  - with --check-run: how well "the model disagrees with the dataset label" finds the
    frames that the hand check (check_labels.py) marked wrong (n) or unsure (u)

Example:
  python scripts/compare_runs.py \
      --a results/Qwen_Qwen2.5-VL-3B-Instruct__test_verified \
      --b results/Qwen_Qwen2.5-VL-7B-Instruct-AWQ__test_verified \
      --check-run results/Qwen_Qwen2.5-VL-7B-Instruct-AWQ__test
"""
import argparse
import collections
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score


def preds(run: Path) -> dict:
    return {r["path"]: r["pred"] for r in map(json.loads, open(run / "predictions.jsonl"))}


def macro_f1(t, p) -> float:
    return f1_score(t, p, labels=sorted(set(t)), average="macro", zero_division=0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", type=Path, required=True, help="result folder of model A")
    ap.add_argument("--b", type=Path, required=True, help="result folder of model B")
    ap.add_argument("--manifest", type=Path, default=Path("splits/test_verified.jsonl"))
    ap.add_argument("--source", default="All_169_Goals", help="clip-name prefix of the source to split out")
    ap.add_argument("--check-run", type=Path, help="result folder of a run on the unchecked manifest")
    ap.add_argument("--check-csv", type=Path, default=Path("splits/test_check.csv"))
    ap.add_argument("--bootstrap", type=int, default=2000)
    args = ap.parse_args()

    rows = [json.loads(line) for line in open(args.manifest) if line.strip()]
    pa, pb = preds(args.a), preds(args.b)
    missing = [r["path"] for r in rows if r["path"] not in pa or r["path"] not in pb]
    if missing:
        raise SystemExit(f"{len(missing)} manifest images lack a prediction in A or B, e.g. {missing[0]}")
    y = [r["label"] for r in rows]
    a = [pa[r["path"]] for r in rows]
    b = [pb[r["path"]] for r in rows]
    na, nb = args.a.name.split("__")[0], args.b.name.split("__")[0]

    # Paired difference, resampling whole clips.
    by_clip = collections.defaultdict(list)
    for i, r in enumerate(rows):
        by_clip[r["clip"]].append(i)
    clips = list(by_clip)
    rng = np.random.default_rng(0)
    diff = []
    for _ in range(args.bootstrap):
        idx = [i for c in rng.choice(len(clips), len(clips)) for i in by_clip[clips[c]]]
        yt = [y[i] for i in idx]
        diff.append(macro_f1(yt, [b[i] for i in idx]) - macro_f1(yt, [a[i] for i in idx]))
    diff = np.array(diff)
    print(f"## {nb} minus {na} on {args.manifest} ({len(rows)} frames, {len(clips)} clips)\n")
    print(f"- macro-F1: A {macro_f1(y, a):.3f}, B {macro_f1(y, b):.3f}, "
          f"B - A = {macro_f1(y, b) - macro_f1(y, a):+.3f} "
          f"(95% interval {np.percentile(diff, 2.5):+.3f} to {np.percentile(diff, 97.5):+.3f}; "
          f"B ahead in {np.mean(diff > 0):.0%} of resamples)")
    right_a = [p == t for p, t in zip(a, y)]
    right_b = [p == t for p, t in zip(b, y)]
    both = sum(x and z for x, z in zip(right_a, right_b))
    print(f"- frames right: both {both}, only A {sum(right_a) - both}, only B {sum(right_b) - both}, "
          f"neither {len(y) - sum(right_a) - sum(right_b) + both}")
    for name, p in (("A", a), ("B", b)):
        top = ", ".join(f"{k} {v}" for k, v in collections.Counter(p).most_common(3))
        print(f"- most common answers, {name}: {top}")

    # Source split.
    src = [r["clip"].startswith(args.source) for r in rows]
    print(f"\n## Frames from '{args.source}*' clips vs the rest\n")
    print(f"| frames | n | accuracy A | accuracy B | wrong 'goal' answers A | wrong 'goal' answers B |")
    print("|---|--:|--:|--:|--:|--:|")
    for name, want in ((args.source, True), ("other", False)):
        ids = [i for i, s in enumerate(src) if s == want]
        acc = lambda p: np.mean([p[i] == y[i] for i in ids]) if ids else float("nan")
        wg = lambda p: sum(p[i] == "goal" != y[i] for i in ids)
        print(f"| {name} | {len(ids)} | {acc(a):.2f} | {acc(b):.2f} | {wg(a)} | {wg(b)} |")
    per = {k: f"{sum(s for s, t in zip(src, y) if t == k)}/{y.count(k)}" for k in sorted(set(y))}
    print("\nshare per class:", ", ".join(f"{k} {v}" for k, v in per.items()))

    # Noise filter test.
    if args.check_run:
        pc = preds(args.check_run)
        chk = [c for c in csv.DictReader(open(args.check_csv)) if c["path"] in pc]
        counts = collections.defaultdict(lambda: collections.Counter())
        for c in chk:
            noisy = c["decision"] in ("n", "u")
            flagged = pc[c["path"]] != c["label"]
            counts[c["label"]][(flagged, noisy)] += 1
        tot = sum(counts.values(), collections.Counter())
        tp, fp, fn, tn = tot[True, True], tot[True, False], tot[False, True], tot[False, False]
        print(f"\n## {args.check_run.name}: disagreement with the dataset label as a noise filter\n")
        print(f"- {len(chk)} hand-checked frames, {tp + fn} of them wrong or unsure ({(tp + fn) / len(chk):.1%})")
        print(f"- flagged {tp + fp}: precision {tp / max(tp + fp, 1):.2f}, recall {tp / max(tp + fn, 1):.2f}")
        print(f"- dropping the flagged frames keeps {tn + fn} frames, of which {fn / max(tn + fn, 1):.1%} are noisy")
        print("\n| label | flagged, noisy | flagged, clean | missed noise | kept, clean |")
        print("|---|--:|--:|--:|--:|")
        for k in sorted(counts):
            c = counts[k]
            print(f"| {k} | {c[True, True]} | {c[True, False]} | {c[False, True]} | {c[False, False]} |")


if __name__ == "__main__":
    main()
