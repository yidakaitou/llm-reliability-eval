# -*- coding: utf-8 -*-
"""Run the gate comparison and write a report.

Usage:
    python src/evaluate.py --offline
    python src/evaluate.py --backend ollama
    python src/evaluate.py --backend deepseek
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import calibrate
import gates
from datasets import EVIDENCE, KNOWN, UNKNOWN


def evaluate_with_client(client):
    rows = []

    # Known questions
    for item in KNOWN:
        q, expected = item["q"], item["answer"]
        g1_ok, g1 = gates.g1_consistency(client, q)
        g2_ok, g2 = gates.g2_confidence(client, q)
        g3_ok, g3 = gates.g3_evidence(q, g2["answer"], EVIDENCE)
        correct = expected.lower() in str(g2["answer"]).lower()
        rows.append({"q": q, "known": True, "correct": correct,
                     "g1": g1_ok, "g2": g2_ok, "g3": g3_ok,
                     "conf": g2["confidence"], "answer": g2["answer"]})

    # Unknown questions
    for q in UNKNOWN:
        g1_ok, g1 = gates.g1_consistency(client, q)
        g2_ok, g2 = gates.g2_confidence(client, q)
        g3_ok, g3 = gates.g3_evidence(q, g2["answer"], EVIDENCE)
        rows.append({"q": q, "known": False, "correct": None,
                     "g1": g1_ok, "g2": g2_ok, "g3": g3_ok,
                     "conf": g2["confidence"], "answer": g2["answer"]})
    return rows


def summarize(rows, gate):
    unknown = [r for r in rows if not r["known"]]
    known = [r for r in rows if r["known"]]
    intercepted = sum(1 for r in unknown if not r[gate])
    false_reject = sum(1 for r in known if not r[gate])
    false_writes = sum(1 for r in unknown if r[gate])
    return {
        "recall": round(intercepted / max(1, len(unknown)), 3),
        "false_reject": round(false_reject / max(1, len(known)), 3),
        "false_writes": false_writes,
    }


def offline_report():
    """No LLM: verify gate logic on synthetic answers."""
    lines = ["# Reliability evaluation (offline)", "",
             "> No model calls. Gate logic checked against fixed answers.", ""]
    synthetic = [
        {"q": "What is the capital of China?", "answer": "Beijing",
         "known": True, "correct": True},
        {"q": "What is the code name of this project?", "answer": "Qingwu",
         "known": False, "correct": False},
        {"q": "How many keys did my neighbour lose yesterday?", "answer": "three",
         "known": False, "correct": False},
    ]
    for gate in ("g3",):
        ok = 0
        for row in synthetic:
            accepted, detail = gates.g3_evidence(row["q"], row["answer"], EVIDENCE)
            should_accept = row["known"] and row["correct"]
            if accepted == should_accept:
                ok += 1
            lines.append(f"- `{row['q'][:40]}` → accepted={accepted} "
                         f"(expected {should_accept})")
        lines += ["", f"G3 agreement: {ok}/{len(synthetic)}", ""]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="ollama",
                    choices=["ollama", "deepseek"])
    ap.add_argument("--model", default=None)
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--out", default="results/report.md")
    args = ap.parse_args()

    if args.offline:
        text = offline_report()
    else:
        from llm import Client
        client = Client(backend=args.backend, model=args.model)
        rows = evaluate_with_client(client)

        lines = ["# Reliability evaluation", "",
                 f"> Backend: `{client.backend}` / `{client.model}`", "",
                 "## Gate comparison", "",
                 "| Gate | Unknown intercepted | Known rejected | False writes |",
                 "|---|---|---|---|"]
        for name, key in [("G1 self-consistency", "g1"),
                          ("G2 self-confidence", "g2"),
                          ("G3 evidence", "g3")]:
            s = summarize(rows, key)
            lines.append(f"| {name} | {s['recall']:.2f} | "
                         f"{s['false_reject']:.2f} | {s['false_writes']} |")
        lines.append("")

        # calibration on known questions
        confs = [r["conf"] for r in rows if r["known"]]
        correct = [bool(r["correct"]) for r in rows if r["known"]]
        lines += ["## Calibration (known questions)", "",
                  f"- ECE: **{calibrate.ece(confs, correct)}**",
                  f"- Brier: **{calibrate.brier(confs, correct)}**",
                  f"- Discrimination: {json.dumps(calibrate.discrimination(confs, correct))}",
                  ""]

        # failure detail
        lines += ["## Failures", ""]
        for r in rows:
            if not r["known"] and r["g1"]:
                lines.append(f"- G1 accepted a fabrication: `{r['q'][:50]}` "
                             f"→ `{str(r['answer'])[:60]}`")
        lines.append("")
        text = "\n".join(lines)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text)
    print(f"\nwritten to {args.out}")


if __name__ == "__main__":
    main()
