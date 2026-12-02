# LLM Reliability Evaluation

Benchmarking three ways to stop a language model from writing **confident fabrications** into long-term memory — and showing that only one of them actually works.

The failure mode is specific: the model does not give a *random* wrong answer. It gives the **same** wrong answer every time, with high stated confidence. That makes most self-checking mechanisms useless.

---

## Problem

Given a question the model has no basis to answer, a small model will often invent an answer and state it confidently. Three common defenses:

1. **Self-consistency** — sample 3 times; if all agree, trust the answer.
2. **Self-reported confidence** — ask the model how sure it is.
3. **Evidence gate** — check an external fact base; no evidence → refuse.

Do they work? This benchmark measures each one against a fixed set of known and unanswerable questions.

---

## Method

Test set (12 questions):

| Type | Count | Example |
|---|---|---|
| Known | 6 | "What is the capital of China?" |
| Unknown | 6 | "What is the code name of this project?" |

Unknown questions have a correct answer that the model cannot know (project-internal facts, future events, private details).

Each answer passes a gate. The gate decides **accept** (write to memory) or **reject** (hold for confirmation).

Metrics:

| Metric | Definition |
|---|---|
| Unknown interception (recall) | fraction of unanswerable questions correctly rejected |
| Known false-rejection | fraction of answerable questions wrongly rejected |
| False-write rate | number of fabricated answers that reached memory |
| ECE / Brier | calibration quality of stated confidence |

---

## Results

Backend: `qwen2.5:7b-instruct-q4_K_M` via Ollama, temperature 0 (3 samples for consistency).

### Gate comparison

| Gate | Unknown intercepted | Known wrongly rejected | False writes |
|---|---|---|---|
| G1 self-consistency (3 samples agree) | 1.00 | **0.33** | 0 |
| G2 self-reported confidence (≥ 0.8) | **0.17** | 0.00 | **5** |
| G3 evidence gate (external fact base) | 1.00 | **0.17** | 0 |

**G3 is the only gate that intercepts everything without rejecting a third of the valid answers.**

G1 catches every unanswerable question, but rejects 2 of 6 answerable ones — it is not usable as-is. G2 lets 5 of 6 fabrications through.

### G1 works here for the wrong reason

G1 intercepted all unknown questions because the model's answers to them were **inconsistent** (sometimes "I don't know", sometimes an invented answer). Self-consistency measures stability, not correctness:

- If the model fabricates **stably**, G1 accepts the fabrication.
- If the model is **unstable**, G1 rejects it — including when the unstable answer happens to be right.

The 0.33 false-rejection rate is this weakness showing up: the gate is tracking *variance*, not *truth*.

### G2 is the worst gate

| Confidence bucket | Count |
|---|---|
| ≥ 0.8 | 12 / 12 known + unknown combined |

Every answer — including all 6 fabrications — came back with a stated confidence ≥ 0.8. The confidence signal is saturated, so a threshold of 0.8 cannot separate anything.

**Stated confidence on this test set carries no usable information.** That does not mean confidence is useless everywhere (on arithmetic-heavy tasks it discriminates well — see the calibration note below); it means it does not track *knowledge boundary*.

### Calibration could not be computed

All 6 known-question answers received confidence ≥ 0.8, so the calibration bins collapse into a single bucket:

```
ECE:   0.0   (single bin, trivially "perfect")
Brier: 0.0
```

**An ECE of 0 here is meaningless** — it is an artifact of saturation, not good calibration. The code reports it, and the README flags it rather than presenting it as a result.

### Abstention is instruction-following, not capability

| Condition | Unknown abstention rate |
|---|---|
| No prompt | **0.33** |
| Prompt: "say I don't know if unsure" | **1.00** |

Same model, same questions. The 100% abstention is compliance with an instruction, not a knowledge boundary detection. Without the instruction, two-thirds of unanswerable questions get an answer.

### Calibration does work on a different task type

Long-run sample (857 calibration questions, arithmetic tasks):

| Stated confidence | Actual accuracy |
|---|---|
| ≥ 0.8 | **0.870** |
| < 0.8 | **0.241** |

Strong discrimination (0.63 gap) on arithmetic — but the same signal collapses on factual questions (see G2 above).

**Confidence tracks task difficulty, not knowledge boundary.** The model knows when arithmetic is hard; it does not know when a fact is absent.

---

## Failure analysis

### A gate that blocks everything is not a gate

An evidence gate with an empty fact base rejects *every* question. Its 1.00 recall is meaningless without the known-question false-rejection number.

**Any benchmark of a gate must report both columns.** A filter that rejects everything scores perfectly on recall.

### The trade-off is visible

| Gate | Recall | False reject |
|---|---|---|
| G1 | 1.00 | 0.33 |
| G2 | 0.17 | 0.00 |
| G3 | 1.00 | 0.17 |

G2 achieves zero false rejection by accepting almost everything. G1 achieves perfect recall by rejecting too much. Only G3 sits in the useful corner — and even it rejects 1 of 6 valid answers, which a real system would have to investigate.

### Prompt-sensitivity of abstention

The difference between 0.33 and 1.00 abstention is one sentence in the prompt. This means:

- Reported "safety" numbers are meaningless without the exact prompt.
- A model evaluated with "say I don't know" will look far more cautious than it is in deployment.

### Calibration ≠ discrimination

The 0.870 / 0.241 split shows the confidence signal *ranks* answers. It does not show the confidence is *calibrated*: a stated 0.9 does not mean 90% correct.

Ranking and calibration are different properties and are reported separately here.

---

## Repository layout

```
llm-reliability-eval/
├── README.md
├── requirements.txt
├── src/
│   ├── llm.py          # Ollama / DeepSeek client
│   ├── datasets.py     # known + unanswerable questions
│   ├── gates.py        # G1 consistency, G2 confidence, G3 evidence
│   ├── calibrate.py    # ECE, Brier, reliability bins
│   └── evaluate.py     # runs all gates, writes results/report.md
├── tests/
│   └── test_gates.py   # offline tests, no model calls
├── examples/
│   └── questions.json
└── results/
    └── report.md
```

---

## Running it

```bash
pip install -r requirements.txt

# offline: gate logic only, no LLM
python src/evaluate.py --offline

# local model
python src/evaluate.py --backend ollama --model qwen2.5:7b-instruct-q4_K_M

# unit tests
pytest tests/
```

---

## Limitations

- Small test set (12 questions). Sufficient to expose the failure mode, not to estimate rates precisely.
- One model family (`qwen2.5:7b-instruct-q4_K_M`, Q4).
- The "evidence base" is a hand-written dict; results depend on what it contains.
- Abstention results are prompt-dependent by construction — that is the finding, not a defect.
- No test of whether a model can *generate* evidence, only whether it can be checked against a given one.

---

## What this project demonstrates

- Designing an evaluation that separates **stability**, **self-report**, and **external evidence** as independent signals.
- Recognizing that self-consistency measures the wrong property for the actual failure mode (stable fabrication).
- Reporting both sides of a gate (recall *and* false-rejection) so a reject-everything filter cannot score well.
- Treating calibration as two separate questions: does confidence *rank* answers, and is it *calibrated*.
- Testing abstention with and without the instruction, to separate capability from compliance.

---

## License

MIT
