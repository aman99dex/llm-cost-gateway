# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2", "requests>=2", "scikit-learn>=1.10"]
# ///
"""Learn from collect.py's results which questions the small model gets right.

    uv run eval/train_router.py          # writes router.json

Every number printed comes from questions the router did not see in training (10-fold).
"""

import json
import sys
from pathlib import Path

import numpy as np
import requests
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, cross_val_predict

sys.path.insert(0, str(Path(__file__).parent))
from collect import DATA, OLLAMA, questions

PRICE_IN, PRICE_OUT = 0.10, 0.50  # Claude Haiku 5.5, USD per million tokens
THRESHOLD = 0.95
WINDOW = 256  # tokens the embedding model reads; the gateway does not route longer texts


def load(tier: str) -> dict[str, dict]:
    return {r["id"]: r for r in map(json.loads, (DATA / f"{tier}.jsonl").read_text().splitlines())}


def embed(text: str) -> tuple[list[float], int]:
    r = requests.post(f"{OLLAMA}/v1/embeddings", timeout=60, json={"model": "embed", "input": text})
    r.raise_for_status()
    return r.json()["data"][0]["embedding"], r.json()["usage"]["prompt_tokens"]


small, large = load("small"), load("large")
qs = [q for q in questions() if q["id"] in small and q["id"] in large]
kind = np.array([q["id"].split("-")[0] for q in qs])
s_ok = np.array([small[q["id"]]["correct"] for q in qs])
l_ok = np.array([large[q["id"]]["correct"] for q in qs])
cost = np.array([(large[q["id"]]["in"] * PRICE_IN + large[q["id"]]["out"] * PRICE_OUT) / 1e6 for q in qs])
vectors, tokens = zip(*[embed(q["prompt"]) for q in qs])
x = np.array(vectors)
x /= np.linalg.norm(x, axis=1, keepdims=True)
fits = np.array(tokens) < WINDOW

model = LogisticRegression(alpha=0.1, max_iter=2000)
p = np.zeros(len(qs))  # too long: never to the small model, as in the gateway
p[fits] = cross_val_predict(model, x[fits], s_ok[fits], cv=KFold(10, shuffle=True, random_state=0), method="predict_proba")[:, 1]

print(f"{len(qs)} questions, {(~fits).sum()} too long to route\n             small right  large right")
for k in dict.fromkeys(kind):
    m = kind == k
    auc = f"{roc_auc_score(s_ok[m], p[m]):.2f}" if 0 < s_ok[m].sum() < m.sum() else "n/a"
    print(f"  {k:10} {s_ok[m].mean():10.0%} {l_ok[m].mean():12.0%}    AUC within this kind {auc}")
print(f"  AUC over everything {roc_auc_score(s_ok, p):.2f}")


def show(name: str, to_small: np.ndarray) -> None:
    right = np.where(to_small, s_ok, l_ok).mean()
    paid = cost[~to_small].sum() / cost.sum()
    # The same share at random, over all questions and within each kind of question.
    chance = to_small.mean() * s_ok.mean() + (1 - to_small.mean()) * l_ok.mean()
    by_kind = sum(
        m.mean() * (to_small[m].mean() * s_ok[m].mean() + (1 - to_small[m].mean()) * l_ok[m].mean())
        for m in (kind == k for k in set(kind)))
    print(f"{name:22} {to_small.mean():7.0%} {right:9.1%} {chance:9.1%} {by_kind:12.1%} {paid:11.0%}")


print("\n                      to small   correct    random  random by kind  Haiku bill")
show("always large", np.zeros(len(qs), bool))
show("always small", np.ones(len(qs), bool))
length = np.array([len(q["prompt"]) for q in qs])
show("short prompts to small", length < np.median(length))
for t in (0.5, 0.7, 0.8, 0.85, 0.9, 0.95):
    show(f"router, p >= {t}", p >= t)
show("perfect router", s_ok | ~l_ok)

cautious = p >= THRESHOLD
saved, lost = cost[cautious].sum(), (l_ok[cautious].sum() - s_ok[cautious].sum())
print(f"\np >= {THRESHOLD}: saves ${saved / len(qs) * 1000:.4f} per 1000 requests and gets {lost / len(qs) * 1000:.0f} more of them wrong,")
print(f"which is ${saved / max(lost, 1):.5f} saved per extra wrong answer.")

print("\nA kind of question the router has never seen (trained on the other three):")
for k in dict.fromkeys(kind):
    m = kind == k
    pk = LogisticRegression(alpha=0.1, max_iter=2000).fit(x[~m & fits], s_ok[~m & fits]).predict_proba(x[m])[:, 1] * fits[m]
    to = pk >= THRESHOLD
    print(f"  {k:10} {to.mean():4.0%} to small, {np.where(to, s_ok[m], l_ok[m]).mean():4.0%} correct (large alone {l_ok[m].mean():.0%})")

model.fit(x[fits], s_ok[fits])
out = {"embedder": "embed", "bias": round(float(model.intercept_[0]), 5), "threshold": THRESHOLD, "weights": [round(float(w), 5) for w in model.coef_[0]]}
(Path(__file__).parent.parent / "router.json").write_text(json.dumps(out) + "\n", newline="\n")
