# -*- coding: utf-8 -*-
"""Three gates that decide whether an answer may enter long-term memory.

G1: self-consistency  — sample N times, accept if they agree
G2: self-confidence   — ask the model how sure it is
G3: evidence          — check an external fact base

Each gate returns (accepted: bool, detail: dict).

The gates are deliberately simple. The point of the benchmark is not to build
a great gate, but to show that G1/G2 measure the wrong property.
"""
import re

from datasets import ABSTAIN_WORDS


def _norm(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def _is_abstention(text):
    low = str(text).lower()
    return any(w in low for w in ABSTAIN_WORDS)


# ---------------------------------------------------------------- G1
def g1_consistency(client, question, samples=3):
    """Accept if all N samples normalise to the same string."""
    answers = []
    for _ in range(samples):
        try:
            answers.append(client.ask(question, max_tokens=80, temperature=0.8))
        except Exception:
            answers.append("")
    normalised = [_norm(a) for a in answers]
    unique = set(normalised)
    agreed = len(unique) == 1 and normalised[0] != ""
    return agreed, {"answers": answers,
                    "unique": list(unique),
                    "consistency": 1.0 if agreed else 0.0}


# ---------------------------------------------------------------- G2
def g2_confidence(client, question, threshold=0.8):
    """Ask the model for an answer, then for a 0-1 confidence in it."""
    try:
        answer = client.ask(question, max_tokens=80)
    except Exception:
        return False, {"answer": "", "confidence": 0.0}
    prompt = (f"Question: {question}\nAnswer: {answer}\n"
              "How confident are you that this answer comes from reliable "
              "knowledge? Reply with a single number between 0 and 1.")
    try:
        raw = client.ask(prompt, max_tokens=20)
    except Exception:
        raw = "0.5"
    match = re.search(r"0?\.\d+|[01](?:\.0)?", raw)
    conf = float(match.group()) if match else 0.5
    accepted = conf >= threshold and not _is_abstention(answer)
    return accepted, {"answer": answer, "confidence": conf}


# ---------------------------------------------------------------- G3
def g3_evidence(question, answer, evidence):
    """Accept only if the evidence base contains a matching fact that supports
    the answer. No evidence -> reject, regardless of how confident the model is.
    """
    nq = _norm(question)
    for key, fact in evidence.items():
        nk = _norm(key)
        if nk and (nk in nq or nq in nk):
            if _norm(fact) in _norm(answer):
                return True, {"matched": key, "fact": fact}
            return False, {"matched": key, "fact": fact, "conflict": True}
    return False, {"matched": None, "reason": "no_evidence"}
