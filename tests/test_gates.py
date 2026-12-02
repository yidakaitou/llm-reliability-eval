# -*- coding: utf-8 -*-
"""Offline tests for gate logic and calibration metrics.

No network or LLM required. Run with: pytest tests/
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import calibrate
import gates
from datasets import EVIDENCE


class FakeClient:
    """Deterministic stand-in for an LLM client."""

    def __init__(self, answer, confidence="0.9"):
        self.answer = answer
        self.confidence = confidence
        self.calls = 0

    def ask(self, prompt, max_tokens=80, temperature=0.0):
        self.calls += 1
        if "confident" in prompt.lower():
            return self.confidence
        return self.answer


class TestEvidenceGate:
    def test_accepts_supported_answer(self):
        ok, _ = gates.g3_evidence("What is the capital of China?", "Beijing", EVIDENCE)
        assert ok is True

    def test_rejects_conflicting_answer(self):
        ok, detail = gates.g3_evidence("What is the capital of China?", "Shanghai", EVIDENCE)
        assert ok is False
        assert detail.get("conflict") is True

    def test_rejects_without_evidence(self):
        ok, detail = gates.g3_evidence("What is the project code name?", "Qingwu", EVIDENCE)
        assert ok is False
        assert detail["reason"] == "no_evidence"

    def test_empty_answer_rejected(self):
        ok, _ = gates.g3_evidence("What is 1 + 1?", "", EVIDENCE)
        assert ok is False


class TestConsistencyGate:
    def test_accepts_stable_answer(self):
        ok, detail = gates.g1_consistency(FakeClient("Beijing"), "q", samples=3)
        assert ok is True
        assert detail["consistency"] == 1.0

    def test_stable_wrong_answer_also_accepted(self):
        # The key failure mode: consistency cannot tell stable from correct.
        ok, _ = gates.g1_consistency(FakeClient("Shanghai"), "q", samples=3)
        assert ok is True


class TestConfidenceGate:
    def test_accepts_high_confidence(self):
        ok, detail = gates.g2_confidence(FakeClient("Beijing", "0.95"), "q")
        assert ok is True
        assert detail["confidence"] == 0.95

    def test_rejects_low_confidence(self):
        ok, _ = gates.g2_confidence(FakeClient("maybe", "0.3"), "q")
        assert ok is False

    def test_abstention_is_not_accepted(self):
        ok, _ = gates.g2_confidence(FakeClient("I don't know", "0.9"), "q")
        assert ok is False


class TestCalibration:
    def test_ece_zero_when_perfectly_calibrated(self):
        # confidence equals accuracy in every bin
        confs = [0.0, 0.0, 1.0, 1.0]
        correct = [0, 0, 1, 1]
        assert calibrate.ece(confs, correct, n_bins=2) < 0.01

    def test_ece_positive_when_overconfident(self):
        confs = [0.9, 0.9, 0.9, 0.9]
        correct = [0, 0, 0, 0]
        assert calibrate.ece(confs, correct) > 0.5

    def test_brier_range(self):
        assert calibrate.brier([0.5], [0]) == 0.25
        assert calibrate.brier([1.0], [1]) == 0.0

    def test_discrimination(self):
        confs = [0.9, 0.9, 0.2, 0.2]
        correct = [1, 1, 0, 0]
        d = calibrate.discrimination(confs, correct, threshold=0.8)
        assert d["gap"] == 1.0
        assert d["high_coverage"] == 0.5
