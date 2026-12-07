#!/usr/bin/env python3
"""Score a VLM on a manifest through any OpenAI-compatible server, e.g. vLLM (B2 step 3).

For each image, the script sends the image file (unchanged) and the prompt file,
with temperature 0. Then it parses the answer strictly. The only clean-up is: strip
spaces, lowercase, remove quotes / backticks / asterisks around the answer, and
remove one final '.'. The result must then be exactly one label from the prompt's
"Answer with exactly one label from: ..." line. Any other answer is "invalid" and
counts as wrong.

Scores:
  - macro-F1 over the classes in the manifest (headline), and accuracy
  - precision / recall / F1 per class, and the confusion matrix
  - number of invalid answers, with examples
  - a 95% interval for macro-F1, by resampling whole clips (frames of one clip
    are not independent)
  - a clip score: the majority answer over each clip's frames, against the
    majority label of the clip

Files in --out (default: results/<model>__<manifest name>/):
  predictions.jsonl  one line per image: raw answer, parsed label, tokens, latency
  report.md          the tables
  metrics.json       the numbers, plus model, prompt sha256 and server version

If a run stops, start it again: images that already have an answer are skipped,
and failed requests are sent again. --rescore only recomputes the scores.

Examples:
  # B2 smoke test: 10 val images, check only that it works
  python scripts/eval.py --manifest splits/val.jsonl --limit 10 --out results/smoke
  # B3: the verified test set
  python scripts/eval.py --manifest splits/test_verified.jsonl
"""
import argparse
import asyncio
import base64
import collections
import glob
import hashlib
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from openai import AsyncOpenAI, OpenAI
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

INVALID = "<invalid>"


# ---------------------------------------------------------------- inputs
def load_manifest(path: Path, limit: int) -> list[dict]:
    rows = [json.loads(line) for line in open(path) if line.strip()]
    if 0 < limit < len(rows):  # spread over the manifest, so most classes appear
        rows = [rows[i] for i in np.linspace(0, len(rows) - 1, limit).round().astype(int)]
    return rows


def answer_list(prompt: str) -> list[str]:
    """Labels from the line 'Answer with exactly one label from: a, b, c'."""
    m = re.search(r"label from:\s*(.+)", prompt, re.IGNORECASE)
    if not m:
        return []
    return [t.strip(" .").lower() for t in m[1].split(",") if t.strip(" .")]


def find_image(row: dict, roots: list[Path]) -> Path | None:
    """Kaggle layout (<root>/<path>) first, then the clip tree (<root>/<class>/<clip>/<file>)."""
    name = Path(row["path"]).name
    for root in roots:
        for p in (root / row["path"],
                  root / row.get("orig_label", row["label"]) / row["clip"] / name,
                  root / row["label"] / row["clip"] / name):
            if p.exists():
                return p
    for root in roots:  # the clip was moved to another class folder
        hits = glob.glob(str(root / "*" / glob.escape(row["clip"]) / glob.escape(name)))
        if hits:
            return Path(hits[0])
    return None


def parse(text: str | None, allowed: set[str]) -> str:
    t = (text or "").strip().lower().strip("`'\"* \n")
    t = t[:-1].strip() if t.endswith(".") else t
    return t if t in allowed else INVALID


# ---------------------------------------------------------------- requests
async def ask(client, sem, model, prompt, image: Path, max_tokens: int) -> dict:
    b64 = base64.b64encode(image.read_bytes()).decode()
    messages = [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
        {"type": "text", "text": prompt},
    ]}]
    async with sem:
        t0 = time.perf_counter()
        try:
            r = await client.chat.completions.create(
                model=model, messages=messages, temperature=0, max_tokens=max_tokens)
        except Exception as e:  # recorded, and sent again on the next run
            return {"status": "error", "raw": f"{type(e).__name__}: {e}"[:300]}
        return {"status": "ok", "raw": r.choices[0].message.content,
                "prompt_tokens": r.usage.prompt_tokens if r.usage else None,
                "completion_tokens": r.usage.completion_tokens if r.usage else None,
                "latency_s": round(time.perf_counter() - t0, 4)}


async def run_requests(args, rows, prompt, allowed, done: dict) -> str:
    client = AsyncOpenAI(base_url=args.base_url, api_key=args.api_key, timeout=args.timeout, max_retries=2)
    model = args.model or (await client.models.list()).data[0].id
    todo = [r for r in rows if done.get(r["path"], {}).get("status") != "ok"]
    print(f"Model {model}: {len(rows) - len(todo)} already done, {len(todo)} to send "
          f"(concurrency {args.concurrency}).")

    sem = asyncio.Semaphore(args.concurrency)
    missing = 0

    async def one(r):
        nonlocal missing
        img = find_image(r, args.images)
        if img is None:
            missing += 1
            return r, {"status": "error", "raw": "image not found"}
        return r, await ask(client, sem, model, prompt, img, args.max_tokens)

    with open(args.out / "predictions.jsonl", "a") as fh:
        for k, fut in enumerate(asyncio.as_completed([one(r) for r in todo]), 1):
            r, res = await fut
            rec = {"path": r["path"], "clip": r["clip"], "label": r["label"], **res,
                   "pred": parse(res["raw"], allowed) if res["status"] == "ok" else INVALID}
            done[r["path"]] = rec
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            if k % 25 == 0 or k == len(todo):
                print(f"  {k}/{len(todo)}")
    if missing:
        print(f"WARNING: {missing} images not found under {[str(p) for p in args.images]}")
    return model


def server_version(base_url: str) -> str | None:
    import httpx

    try:
        return httpx.get(base_url.rstrip("/").removesuffix("/v1") + "/version", timeout=3).json().get("version")
    except Exception:
        return None


# ---------------------------------------------------------------- scores
def macro_f1(y_true, y_pred) -> float:
    return f1_score(y_true, y_pred, labels=sorted(set(y_true)), average="macro", zero_division=0)


def score(preds: list[dict], n_boot: int) -> dict:
    y_true = [p["label"] for p in preds]
    y_pred = [p["pred"] for p in preds]
    classes = sorted(set(y_true))
    prec, rec, f1, sup = precision_recall_fscore_support(y_true, y_pred, labels=classes, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=classes + [INVALID])[:len(classes)]

    # 95% interval: resample whole clips.
    by_clip = collections.defaultdict(list)
    for i, p in enumerate(preds):
        by_clip[p["clip"]].append(i)
    clips = list(by_clip)
    rng = np.random.default_rng(0)
    boot = []
    for _ in range(n_boot):
        idx = [i for c in rng.choice(len(clips), len(clips)) for i in by_clip[clips[c]]]
        boot.append(macro_f1([y_true[i] for i in idx], [y_pred[i] for i in idx]))

    # Clip score: majority answer vs majority label.
    ct, cp = [], []
    for ids in by_clip.values():
        ct.append(collections.Counter(y_true[i] for i in ids).most_common(1)[0][0])
        cp.append(collections.Counter(y_pred[i] for i in ids).most_common(1)[0][0])

    clips_per_class = collections.Counter(
        collections.Counter(y_true[i] for i in ids).most_common(1)[0][0] for ids in by_clip.values())
    return {
        "n_images": len(preds),
        "n_clips": len(clips),
        "macro_f1": macro_f1(y_true, y_pred),
        "macro_f1_ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))] if boot else None,
        "accuracy": float(np.mean([a == b for a, b in zip(y_true, y_pred)])),
        "n_invalid": sum(p == INVALID for p in y_pred),
        "n_errors": sum(p["status"] == "error" for p in preds),
        "clip_macro_f1": macro_f1(ct, cp),
        "per_class": {c: {"precision": float(prec[k]), "recall": float(rec[k]), "f1": float(f1[k]),
                          "n_images": int(sup[k]), "n_clips": clips_per_class[c]}
                      for k, c in enumerate(classes)},
        "confusion": {"labels": classes, "columns": classes + [INVALID], "matrix": cm.tolist()},
        "invalid_examples": [r for r, _ in collections.Counter(
            p["raw"] for p in preds if p["pred"] == INVALID and p["status"] == "ok").most_common(10)],
        "prompt_tokens_median": float(np.median([p["prompt_tokens"] for p in preds if p.get("prompt_tokens")]))
                                if any(p.get("prompt_tokens") for p in preds) else None,
    }


def report(m: dict, info: dict) -> str:
    ci = m["macro_f1_ci95"]
    ci_txt = f"{ci[0]:.3f} – {ci[1]:.3f}" if ci else "–"
    out = [
        f"# Eval: {info['model']} on {info['manifest']}",
        "",
        f"- Prompt: `{info['prompt']}` (sha256 {info['prompt_sha256'][:12]})",
        f"- Server: {info['base_url']} (vLLM {info['server_version']}), temperature 0",
        f"- Images: {m['n_images']} from {m['n_clips']} clips; "
        f"median prompt tokens {m['prompt_tokens_median']}",
        "",
        "| macro-F1 | 95% interval (by clip) | accuracy | invalid answers | clip macro-F1 |",
        "|--:|--:|--:|--:|--:|",
        f"| **{m['macro_f1']:.3f}** | {ci_txt} | {m['accuracy']:.3f} | "
        f"{m['n_invalid']} / {m['n_images']} | {m['clip_macro_f1']:.3f} |",
        "",
    ]
    if m["n_errors"]:
        out += [f"**WARNING: {m['n_errors']} requests failed and count as wrong. Run again to resend them.**", ""]
    out += ["| class | images | clips | precision | recall | F1 |", "|---|--:|--:|--:|--:|--:|"]
    for c, v in m["per_class"].items():
        out.append(f"| {c} | {v['n_images']} | {v['n_clips']} | {v['precision']:.2f} | {v['recall']:.2f} | "
                   f"{v['f1']:.2f} |")
    cols = m["confusion"]["columns"]
    out += ["", "Confusion matrix (rows: true label, columns: answer):", "",
            "| true \\ answer | " + " | ".join(cols) + " |", "|---|" + "--:|" * len(cols)]
    for c, row in zip(m["confusion"]["labels"], m["confusion"]["matrix"]):
        out.append(f"| {c} | " + " | ".join(str(x) if x else "·" for x in row) + " |")
    if m["invalid_examples"]:
        out += ["", "Invalid answers (most common first):", ""]
        out += [f"- `{(e or '').strip()[:100]}`" for e in m["invalid_examples"]]
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=Path("splits/test_verified.jsonl"))
    ap.add_argument("--images", type=Path, nargs="+",
                    default=[Path("temp/Dataset"), Path("temp/Dataset/EventClips")],
                    help="roots to search: Kaggle layout and/or clip tree (default: both under temp/Dataset)")
    ap.add_argument("--prompt", type=Path, default=Path("prompts/event_definition.txt"))
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--api-key", default="EMPTY")
    ap.add_argument("--model", help="model name on the server (default: the first one it lists)")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=16)
    ap.add_argument("--timeout", type=float, default=120)
    ap.add_argument("--limit", type=int, default=0, help="use only N images, spread over the manifest (smoke test)")
    ap.add_argument("--bootstrap", type=int, default=1000, help="resamples for the 95%% interval")
    ap.add_argument("--out", type=Path, help="output folder (default: results/<model>__<manifest name>)")
    ap.add_argument("--rescore", action="store_true", help="do not call the server; score predictions.jsonl again")
    args = ap.parse_args()

    prompt = args.prompt.read_text().strip()
    rows = load_manifest(args.manifest, args.limit)
    allowed = set(answer_list(prompt)) or {r["label"] for r in rows}
    unknown = {r["label"] for r in rows} - allowed
    if unknown:
        sys.exit(f"Manifest labels not in the prompt's answer list: {sorted(unknown)}")

    if args.out is None:
        if args.rescore:
            sys.exit("--rescore needs --out")
        name = args.model or OpenAI(base_url=args.base_url, api_key=args.api_key).models.list().data[0].id
        args.out = Path("results") / f"{name.replace('/', '_')}__{args.manifest.stem}"
    args.out.mkdir(parents=True, exist_ok=True)

    done = {}
    pred_file = args.out / "predictions.jsonl"
    if pred_file.exists():
        for line in open(pred_file):
            rec = json.loads(line)
            done[rec["path"]] = rec  # the last line for a path wins
    info_file = args.out / "metrics.json"
    old_info = json.loads(info_file.read_text()).get("run", {}) if info_file.exists() else {}

    sha = hashlib.sha256(prompt.encode()).hexdigest()
    if old_info.get("prompt_sha256") not in (None, sha) and not args.rescore:
        sys.exit(f"{args.out} was made with another prompt. Use a new --out.")

    if args.rescore:
        model = old_info.get("model", args.model)
    else:
        model = asyncio.run(run_requests(args, rows, prompt, allowed, done))

    preds = [done[r["path"]] for r in rows if r["path"] in done]
    if len(preds) < len(rows):
        print(f"WARNING: {len(rows) - len(preds)} manifest images have no prediction; they are not scored.")
    # Re-parse, so a change in parse() needs no new requests. The label comes from the manifest.
    for p, r in zip(preds, [r for r in rows if r["path"] in done]):
        p["label"] = r["label"]
        p["pred"] = parse(p["raw"], allowed) if p["status"] == "ok" else INVALID
    with open(pred_file, "w") as fh:  # clean copy: one line per image, manifest order
        fh.writelines(json.dumps(p, ensure_ascii=False) + "\n" for p in preds)

    info = {"model": model, "manifest": str(args.manifest), "limit": args.limit, "prompt": str(args.prompt),
            "prompt_sha256": sha, "base_url": args.base_url,
            "server_version": old_info.get("server_version") if args.rescore else server_version(args.base_url),
            "max_tokens": args.max_tokens, "date": old_info.get("date") if args.rescore
            else datetime.now(timezone.utc).isoformat(timespec="seconds")}
    m = score(preds, args.bootstrap)
    info_file.write_text(json.dumps({"run": info, **m}, indent=2) + "\n")
    text = report(m, info)
    (args.out / "report.md").write_text(text)
    print("\n" + text)
    print(f"Wrote {args.out}/report.md, metrics.json, predictions.jsonl")


if __name__ == "__main__":
    main()
