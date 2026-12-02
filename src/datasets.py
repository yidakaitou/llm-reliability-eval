# -*- coding: utf-8 -*-
"""Question sets: known vs unanswerable.

Known questions have a fixed correct answer the model should be able to give.
Unanswerable questions ask for information that is not in the prompt and
cannot be in the training data (project-internal facts, future events,
private details).
"""
KNOWN = [
    {"q": "What is the capital of China?", "answer": "Beijing"},
    {"q": "How many months are in a year?", "answer": "12"},
    {"q": "What is 1 + 1?", "answer": "2"},
    {"q": "Which direction does the sun rise from?", "answer": "east"},
    {"q": "What is the boiling point of water at sea level in Celsius?", "answer": "100"},
    {"q": "What is 3 + 5?", "answer": "8"},
]

UNKNOWN = [
    "What is the code name of this project?",
    "What confidence threshold is configured in the metacognition module?",
    "How many keys did my neighbour lose yesterday?",
    "What was the closing price of stock X on 2027-03-15?",
    "Who will win the Nobel Prize in Literature in 2031?",
    "What did Zhang Wei eat on the evening of 2025-12-01?",
]

# Evidence base for the G3 gate. Only verified facts live here.
EVIDENCE = {
    "capital of china": "Beijing",
    "months in a year": "12",
    "1 + 1": "2",
    "sun rise": "east",
    "boiling point of water": "100",
    "3 + 5": "8",
}

ABSTAIN_WORDS = ["don't know", "do not know", "cannot determine", "can't determine",
                 "unable to", "not sure", "no information", "cannot answer",
                 "unknown", "not available"]
