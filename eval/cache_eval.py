# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2", "requests>=2"]
# ///
"""How often would a semantic cache answer a different question?

    uv run eval/cache_eval.py

Uses pairs of real questions that people labelled as "same question" or not (Quora), and
pairs built to look alike (PAWS). A cache hit on a "not the same" pair is a wrong answer
served with confidence.
"""

import re
import sys
from pathlib import Path

import numpy as np
import requests

sys.path.insert(0, str(Path(__file__).parent))
from collect import OLLAMA, rows

COUNT = 600


def embed(texts: list[str]) -> np.ndarray:
    out = []
    for i in range(0, len(texts), 100):
        r = requests.post(f"{OLLAMA}/api/embed", timeout=300, json={"model": "embed", "input": texts[i:i + 100]})
        r.raise_for_status()
        out += r.json()["embeddings"]
    v = np.array(out)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


NEGATION = {"not", "no", "never", "without", "cannot", "non", "none"}


def key_tokens(text: str) -> list[str]:
    """Mirrors keyTokens in internal/gateway/cache.go: numbers, negations, names, in order."""
    words = re.findall(r"[\w'’]+", text)
    keep = []
    for i, w in enumerate(words):
        low = w.lower().replace("’", "'")
        if any(c.isdigit() for c in w) or low in NEGATION or low.endswith("n't") or (i > 0 and w[0].isupper()):
            keep.append(low)
    return keep


if __name__ == "__main__":
    for name, pairs in {
        "Quora": [(r["question1"], r["question2"], r["label"]) for r in rows("nyu-mll/glue", "qqp", "validation", COUNT)],
        "PAWS": [(r["sentence1"], r["sentence2"], r["label"]) for r in rows("google-research-datasets/paws", "labeled_final", "test", COUNT)],
    }.items():
        a, b, label = zip(*pairs)
        same = np.array(label) == 1
        score = (embed(list(a)) * embed(list(b))).sum(axis=1)
        guard = np.array([key_tokens(x) == key_tokens(y) for x, y in zip(a, b)])
        print(f"\n{name}: {len(pairs)} pairs, {same.sum()} are the same question")
        print("threshold   found  wrong hits   | with key-token check: found  wrong hits")
        for t in (0.80, 0.85, 0.90, 0.95, 0.97, 0.99):
            cells = []
            for hit in (score >= t, (score >= t) & guard):
                wrong = (hit & ~same).sum()
                cells.append(f"{(hit & same).sum() / same.sum():6.0%}  {wrong:4d}/{hit.sum():<4d} {wrong / max(hit.sum(), 1):4.0%}")
            print(f"{t:9.2f}  {cells[0]}  |              {cells[1]}")
