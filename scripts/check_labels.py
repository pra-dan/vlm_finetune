#!/usr/bin/env python3
"""Hand-check the labels of a manifest (B2): y = correct, n = wrong, u = unsure.

The tool shows each image with its label and that label's definition from the
prompt file. Each answer is saved at once to the check file (CSV), so you can quit
and continue later. When every image has an answer, the tool writes the verified
manifest and a summary:

    y  label is correct           -> kept as it is
    n  label is wrong             -> you pick the right class; kept with the new label
                                     (the old one is in "orig_label")
    u  unsure, or no class fits   -> dropped

Keys:
    y / n / u        answer (after n: press 1-9 for the right class, Esc cancels)
    Left / Right     go back / forward, to see or change an answer
    q / Escape       save and quit

Files (default names come from the manifest name, e.g. splits/test.jsonl):
    splits/test_check.csv        your answers
    splits/test_verified.jsonl   the verified manifest (only when all are answered)
    splits/test_check.md         counts per class: correct, fixed, dropped

Example:
    python scripts/check_labels.py --manifest splits/test.jsonl \
        --images temp/Dataset/EventClips --prompt prompts/event_definition.txt
    python scripts/check_labels.py --manifest splits/test.jsonl --export   # no window
"""
import argparse
import collections
import csv
import json
import re
import sys
from pathlib import Path

KEYS = "1234567890"
FIELDS = ["path", "label", "clip", "decision", "new_label"]


# ---------------------------------------------------------------- data (no window)
def load_manifest(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path) if line.strip()]


def load_definitions(prompt: Path | None) -> dict[str, str]:
    """'- corner: A corner kick. ...' -> {'corner': 'A corner kick. ...'}"""
    if not prompt or not prompt.exists():
        return {}
    defs = {}
    for line in prompt.read_text().splitlines():
        m = re.match(r"^\s*-\s*(\w+)\s*:\s*(.+)$", line)
        if m:
            defs[m[1]] = m[2].replace("**", "")
    return defs


def find_image(row: dict, images: Path) -> Path | None:
    """Try <images>/<path> (Kaggle layout), then <images>/<label>/<clip>/<file> (clip tree)."""
    for p in (images / row["path"], images / row["label"] / row["clip"] / Path(row["path"]).name):
        if p.exists():
            return p
    return None


def load_answers(check: Path) -> dict[str, dict]:
    if not check.exists():
        return {}
    with open(check, newline="") as fh:
        return {r["path"]: r for r in csv.DictReader(fh)}


def save_answers(check: Path, rows: list[dict], answers: dict[str, dict]) -> None:
    tmp = check.with_suffix(".tmp")
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS)
        w.writeheader()
        for r in rows:  # manifest order
            if r["path"] in answers:
                w.writerow({k: answers[r["path"]].get(k, "") for k in FIELDS})
    tmp.replace(check)  # never leaves a half-written file


def export(rows: list[dict], answers: dict[str, dict], out: Path, summary: Path) -> bool:
    """Write the verified manifest and the summary. Returns False if answers are missing."""
    missing = [r for r in rows if r["path"] not in answers]
    if missing:
        print(f"{len(missing)} of {len(rows)} images have no answer yet. Nothing exported.")
        return False

    per = collections.defaultdict(collections.Counter)
    fixes = collections.Counter()
    with open(out, "w") as fh:
        for r in rows:
            a = answers[r["path"]]
            per[r["label"]][a["decision"]] += 1
            if a["decision"] == "u":
                continue
            rec = dict(r)
            if a["decision"] == "n":
                rec["orig_label"], rec["label"] = r["label"], a["new_label"]
                fixes[r["label"], a["new_label"]] += 1
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    lines = ["| label | checked | correct (y) | fixed (n) | dropped (u) | wrong or unsure |",
             "|---|--:|--:|--:|--:|--:|"]
    tot = collections.Counter()
    for c in sorted(per):
        n, y, f, u = sum(per[c].values()), per[c]["y"], per[c]["n"], per[c]["u"]
        tot.update({"n": n, "y": y, "f": f, "u": u})
        lines.append(f"| {c} | {n} | {y} | {f} | {u} | {100 * (f + u) / n:.0f}% |")
    lines.append(f"| **total** | {tot['n']} | {tot['y']} | {tot['f']} | {tot['u']} | "
                 f"{100 * (tot['f'] + tot['u']) / tot['n']:.0f}% |")
    if fixes:
        lines += ["", "Fixes (dataset label -> your label):", ""]
        lines += [f"- {a} -> {b}: {k}" for (a, b), k in sorted(fixes.items(), key=lambda kv: -kv[1])]
    summary.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nWrote {out} ({tot['y'] + tot['f']} images) and {summary}")
    return True


# ---------------------------------------------------------------- window
class App:
    def __init__(self, root, rows, answers, classes, defs, images, args):
        import tkinter as tk

        self.tk = tk
        self.root, self.rows, self.answers = root, rows, answers
        self.classes, self.defs, self.images, self.args = classes, defs, images, args
        self.picking = False
        self.photo = None
        unanswered = [i for i, r in enumerate(rows) if r["path"] not in answers]
        self.i = unanswered[0] if unanswered else 0

        root.title("Label check")
        root.configure(bg="#1e1e1e")
        style = {"bg": "#1e1e1e", "fg": "#e6e6e6", "anchor": "w", "justify": "left"}
        self.progress = tk.Label(root, font=("Helvetica", 11), **style)
        self.label = tk.Label(root, font=("Helvetica", 20, "bold"), **style)
        self.defn = tk.Label(root, font=("Helvetica", 12), wraplength=args.width, **style)
        self.image = tk.Label(root, bg="#1e1e1e")
        self.clip = tk.Label(root, font=("Helvetica", 9), **{**style, "fg": "#9a9a9a"})
        self.help = tk.Label(root, font=("Helvetica", 12), wraplength=args.width, **style)
        for w in (self.progress, self.label, self.defn, self.image, self.clip, self.help):
            w.pack(fill="x", padx=12, pady=3)
        root.bind("<Key>", self.on_key)
        root.protocol("WM_DELETE_WINDOW", self.quit)
        self.show()

    def show(self):
        from PIL import Image, ImageTk

        r = self.rows[self.i]
        done = sum(x["path"] in self.answers for x in self.rows)
        self.progress.config(text=f"Image {self.i + 1} / {len(self.rows)}    answered {done} / {len(self.rows)}")

        a = self.answers.get(r["path"])
        now = ""
        if a:
            now = {"y": "   [answer: y]", "u": "   [answer: u]"}.get(a["decision"], f"   [answer: n -> {a['new_label']}]")
        self.label.config(text=f"Label: {r['label']}{now}", fg="#ffd479" if a else "#e6e6e6")
        self.defn.config(text=self.defs.get(r["label"], ""))
        self.clip.config(text=f"{r['clip']}    {Path(r['path']).name}")

        p = find_image(r, self.images)
        if p is None:
            self.image.config(image="", text=f"Image not found: {r['path']}", fg="#ff6b6b")
        else:
            im = Image.open(p).convert("RGB")
            h = round(im.height * self.args.width / im.width)
            self.photo = ImageTk.PhotoImage(im.resize((self.args.width, h), Image.LANCZOS))
            self.image.config(image=self.photo, text="")

        if self.picking:
            opts = "    ".join(f"{KEYS[k]} {c}" for k, c in enumerate(self.classes))
            self.help.config(text=f"Right class?   {opts}      (Esc cancels)", fg="#ffd479")
        elif done == len(self.rows):
            self.help.config(text=f"All answered. Wrote {self.args.out.name}. You can still change answers "
                                  "(← → then y / n / u). q quits.", fg="#8fd18f")
        else:
            self.help.config(text="y correct    n wrong    u unsure/drop    ← → move    q quit", fg="#e6e6e6")

    def answer(self, decision, new_label=""):
        r = self.rows[self.i]
        if decision == "n" and new_label == r["label"]:
            decision, new_label = "y", ""  # picked the same class: the label was right
        self.answers[r["path"]] = {"path": r["path"], "label": r["label"], "clip": r["clip"],
                                   "decision": decision, "new_label": new_label}
        save_answers(self.args.check, self.rows, self.answers)
        if len(self.answers) == len(self.rows):
            export(self.rows, self.answers, self.args.out, self.args.summary)
        # Go to the next unanswered image (after this one, else from the start).
        order = list(range(self.i + 1, len(self.rows))) + list(range(0, self.i + 1))
        nxt = [j for j in order if self.rows[j]["path"] not in self.answers]
        self.i = nxt[0] if nxt else min(self.i + 1, len(self.rows) - 1)

    def on_key(self, ev):
        k = ev.keysym
        if self.picking:
            if k in ("Escape", "BackSpace"):
                self.picking = False
            elif ev.char and ev.char in KEYS[:len(self.classes)]:
                self.picking = False
                self.answer("n", self.classes[KEYS.index(ev.char)])
        elif k in ("y", "Y"):
            self.answer("y")
        elif k in ("u", "U"):
            self.answer("u")
        elif k in ("n", "N"):
            self.picking = True
        elif k in ("Left", "BackSpace"):
            self.i = max(self.i - 1, 0)
        elif k == "Right":
            self.i = min(self.i + 1, len(self.rows) - 1)
        elif k in ("q", "Q", "Escape"):
            return self.quit()
        self.show()

    def quit(self):
        save_answers(self.args.check, self.rows, self.answers)
        done = sum(r["path"] in self.answers for r in self.rows)
        print(f"Saved {done} / {len(self.rows)} answers to {self.args.check}")
        self.root.destroy()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=Path("splits/test.jsonl"))
    ap.add_argument("--images", type=Path, default=Path("temp/Dataset/EventClips"),
                    help="folder with the Kaggle layout or the clip tree (both are tried)")
    ap.add_argument("--prompt", type=Path, default=Path("prompts/event_definition.txt"),
                    help="prompt file; its '- label: ...' lines are shown as definitions")
    ap.add_argument("--check", type=Path, help="answers CSV (default: <manifest>_check.csv)")
    ap.add_argument("--out", type=Path, help="verified manifest (default: <manifest>_verified.jsonl)")
    ap.add_argument("--width", type=int, default=960, help="image width on screen, in pixels")
    ap.add_argument("--export", action="store_true", help="only write the outputs from the saved answers")
    args = ap.parse_args()

    stem = args.manifest.with_suffix("")
    args.check = args.check or Path(f"{stem}_check.csv")
    args.out = args.out or Path(f"{stem}_verified.jsonl")
    args.summary = Path(f"{stem}_check.md")

    rows = load_manifest(args.manifest)
    answers = load_answers(args.check)
    classes = sorted({r["label"] for r in rows})
    if len(classes) > len(KEYS):
        sys.exit(f"{len(classes)} classes; the class keys support at most {len(KEYS)}.")

    if args.export:
        sys.exit(0 if export(rows, answers, args.out, args.summary) else 1)

    missing = [r["path"] for r in rows if find_image(r, args.images) is None]
    if missing:
        print(f"WARNING: {len(missing)} images not found under {args.images}, e.g. {missing[0]}")

    import tkinter as tk

    root = tk.Tk()
    App(root, rows, answers, classes, load_definitions(args.prompt), args.images, args)
    root.mainloop()


if __name__ == "__main__":
    main()
