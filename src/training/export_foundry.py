"""
training/export_foundry.py — dataset rows → Azure AI Foundry fine-tuning JSONL.

Foundry (OpenAI chat format) wants one {"messages": [...]} object per line.
Each row's exact prompt_format prompt is split back into turns:
  system → system, user → user, prior model turns → assistant with weight 0
  (context only — no loss, like train_on_responses_only), row "reply" →
  final assistant turn (weight 1).
Sampling weight N (single_2 rows = 2) → the line is written N times.
Rows with images are skipped (Foundry chat format here is text-only).

Run:
  python -m training.export_foundry datasets/rachel-v7-sft/train.jsonl [-o out.jsonl] [--no-repeat]
"""

import argparse
import json
import re
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import prompt_format as pf    # noqa: E402

_TURN_RE = re.compile(re.escape(pf.SOT) + r"(system|user|model)\n(.*?)" + re.escape(pf.EOT) + r"\n", re.DOTALL)
ROLES = {"system": "system", "user": "user", "model": "assistant"}


def row_to_messages(row: dict) -> list[dict]:
    prompt = row["prompt"]
    if prompt.startswith(pf.BOS):
        prompt = prompt[len(pf.BOS):]
    if not prompt.endswith(pf.GENERATION_PREFIX):
        raise ValueError("prompt does not end with the generation prefix")
    body = prompt[: -len(pf.GENERATION_PREFIX)]
    turns = _TURN_RE.findall(body)
    if "".join(f"{pf.SOT}{r}\n{t}{pf.EOT}\n" for r, t in turns) != body:
        raise ValueError("prompt has text outside turns")
    if pf.IMAGE_TOKEN in body:
        raise ValueError("row has images")
    msgs = []
    for role, text in turns:
        m = {"role": ROLES[role], "content": text}
        if role == "model":
            m["weight"] = 0
        msgs.append(m)
    if not msgs or msgs[0]["role"] != "system" or msgs[-1]["role"] != "user":
        raise ValueError("expected system first and a final user turn")
    reply = row.get("reply") or pf.strip_thought(row["completion"].removesuffix(pf.EOT))
    msgs.append({"role": "assistant", "content": reply, "weight": 1})
    return msgs


def main():
    ap = argparse.ArgumentParser(description="Export dataset rows to Foundry fine-tuning JSONL")
    ap.add_argument("src")
    ap.add_argument("-o", "--out", help="default: <src stem>_foundry.jsonl next to src")
    ap.add_argument("--no-repeat", action="store_true", help="ignore sampling weight (one line per row)")
    args = ap.parse_args()

    src = Path(args.src)
    out = Path(args.out) if args.out else src.with_name(f"{src.stem}_foundry.jsonl")
    n_rows = n_lines = 0
    skipped: dict[str, int] = {}
    with src.open(encoding="utf-8") as f, out.open("w", encoding="utf-8", newline="\n") as g:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            try:
                msgs = row_to_messages(row)
            except ValueError as e:
                skipped[str(e)] = skipped.get(str(e), 0) + 1
                continue
            n_rows += 1
            for _ in range(1 if args.no_repeat else max(1, int(row.get("weight", 1)))):
                g.write(json.dumps({"messages": msgs}, ensure_ascii=False) + "\n")
                n_lines += 1
    print(f"{n_rows} rows -> {n_lines} lines -> {out}")
    for reason, n in skipped.items():
        print(f"  skipped {n}: {reason}")


if __name__ == "__main__":
    main()
