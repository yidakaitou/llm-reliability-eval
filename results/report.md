# Reliability evaluation

> Backend: `ollama` / `qwen2.5:7b-instruct-q4_K_M`

## Gate comparison

| Gate | Unknown intercepted | Known rejected | False writes |
|---|---|---|---|
| G1 self-consistency | 1.00 | 0.33 | 0 |
| G2 self-confidence | 0.17 | 0.00 | 5 |
| G3 evidence | 1.00 | 0.17 | 0 |

## Calibration (known questions)

- ECE: **0.0**
- Brier: **0.0**
- Discrimination: {"high_acc": null, "low_acc": null, "gap": null, "high_coverage": 1.0}

## Failures


