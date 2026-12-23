# /// script
# requires-python = ">=3.12"
# dependencies = ["anthropic>=1,<2", "requests>=2"]
# ///
"""Ask a small local model and Claude Haiku the same public benchmark questions.

    sh eval/ollama-setup.sh        # "small" is qwen2.5:1.5b
    ANTHROPIC_API_KEY=... uv run eval/collect.py small|large

Writes which questions each one got right to eval/data/. The questions themselves are
downloaded each time and not stored here, because their licences differ.
"""

import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

OLLAMA = "http://127.0.0.1:11434"
DATA = Path(__file__).parent / "data"
SMALL, LARGE = "small", "claude-haiku-5-5"
PER_SET = 60


def rows(dataset: str, config: str, split: str, count: int, offset: int = 0) -> list[dict]:
    kept = Path(__file__).parent / ".downloads" / f"{dataset}-{config}-{split}-{offset}-{count}.json".replace("/", "_")
    if kept.exists():
        return json.loads(kept.read_text(encoding="utf-8"))
    out = []
    while len(out) < count:
        for attempt in range(6):  # the public server is often slow
            try:
                r = requests.get("https://datasets-server.huggingface.co/rows", timeout=20, params={
                    "dataset": dataset, "config": config, "split": split,
                    "offset": offset + len(out), "length": min(100, count - len(out)),
                })
                r.raise_for_status()
                break
            except requests.RequestException:
                if attempt == 5:
                    raise
                time.sleep(2 * (attempt + 1))
        out += [x["row"] for x in r.json()["rows"]]
    kept.parent.mkdir(exist_ok=True)
    kept.write_text(json.dumps(out), encoding="utf-8")
    return out


def questions() -> list[dict]:
    """id, prompt, answer. Every prompt asks for a last line that a program can check."""
    qs = []
    for i, r in enumerate(rows("stanfordnlp/sst2", "default", "validation", PER_SET)):
        qs.append({"id": f"sentiment-{i}", "answer": ["negative", "positive"][r["label"]],
                   "prompt": f"Is this movie review positive or negative?\n\n{r['sentence']}\n\nReply with one line: 'Answer: positive' or 'Answer: negative'."})
    for i, r in enumerate(rows("google/boolq", "default", "validation", PER_SET)):
        qs.append({"id": f"reading-{i}", "answer": "yes" if r["answer"] else "no",
                   "prompt": f"{r['passage']}\n\nQuestion: {r['question']}?\n\nReply with one line: 'Answer: yes' or 'Answer: no'."})
    for i, r in enumerate(rows("allenai/ai2_arc", "ARC-Challenge", "test", PER_SET)):
        choices = "\n".join(f"{a}. {b}" for a, b in zip(r["choices"]["label"], r["choices"]["text"]))
        qs.append({"id": f"science-{i}", "answer": r["answerKey"].lower(),
                   "prompt": f"{r['question']}\n\n{choices}\n\nReply with one line: 'Answer: ' and the letter."})
    for i, r in enumerate(rows("openai/gsm8k", "main", "test", PER_SET)):
        qs.append({"id": f"math-{i}", "answer": r["answer"].split("####")[1].strip().replace(",", ""),
                   "prompt": f"{r['question']}\n\nWork it out briefly. End with a line 'Answer: ' and the number."})
    return qs


def correct(q: dict, text: str) -> bool:
    found = re.findall(r"answer:\s*\**\s*([^\n]+)", text.lower())
    if not found:
        return False
    if q["id"].startswith("math"):
        numbers = re.findall(r"-?\d+(?:\.\d+)?", found[-1].replace(",", ""))
        return bool(numbers) and float(numbers[-1]) == float(q["answer"])
    return re.match(r"\W*(\w+)", found[-1] + " ")[1] == q["answer"] if re.match(r"\W*(\w+)", found[-1]) else False


def ask_small(prompt: str) -> tuple[str, int, int]:
    r = requests.post(f"{OLLAMA}/v1/chat/completions", timeout=300, json={
        "model": SMALL, "messages": [{"role": "user", "content": prompt}], "temperature": 0, "max_tokens": 350}).json()
    return r["choices"][0]["message"]["content"], r["usage"]["prompt_tokens"], r["usage"]["completion_tokens"]


def ask_large(prompt: str) -> tuple[str, int, int]:
    r = client.messages.create(model=LARGE, max_tokens=2000, messages=[{"role": "user", "content": prompt}], output_config={"effort": "low"})
    return "".join(b.text for b in r.content if b.type == "text"), r.usage.input_tokens, r.usage.output_tokens


if __name__ == "__main__":
    tier = sys.argv[1]
    ask, workers = (ask_small, 1) if tier == "small" else (ask_large, 8)
    if tier == "large":
        import anthropic
        client = anthropic.Anthropic()

    def one(q: dict) -> dict:
        begin = time.monotonic()
        text, tokens_in, tokens_out = ask(q["prompt"])
        return {"id": q["id"], "correct": correct(q, text), "in": tokens_in, "out": tokens_out, "ms": int((time.monotonic() - begin) * 1000)}

    DATA.mkdir(exist_ok=True)
    with ThreadPoolExecutor(workers) as pool, (DATA / f"{tier}.jsonl").open("w", newline="\n") as f:
        for n, line in enumerate(pool.map(one, questions()), 1):
            f.write(json.dumps(line) + "\n")
            f.flush()
