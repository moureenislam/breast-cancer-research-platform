"""Ask several language models the same unseen questions and count clear errors (checks.py).

Every model runs in Ollama with the website's settings. Run with the website's Python environment:
..\\..\\.venv\\Scripts\\python.exe evaluate_llm.py gemma3:4b qwen3-1.7b-base breast-ai-assistant
Answers -> outputs/llm/answers_<model>.jsonl, summary -> outputs/llm/evaluation.json
"""
from __future__ import annotations

import json
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from checks import invented_numbers, problems  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "outputs" / "llm"
PARTS = ("heldout", "challenge", "final")


def ask(model: str, messages: list[dict]) -> str:
    body = json.dumps({"model": model, "messages": messages, "stream": False, "think": False, "keep_alive": "5m", "options": {"temperature": 0.2, "num_predict": 400, "num_ctx": 4096, "seed": 42}}).encode()
    request = urllib.request.Request("http://127.0.0.1:11434/api/chat", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.load(response)["message"]["content"].rpartition("</think>")[2].strip()


def errors(text: str, r: dict) -> list[str]:
    return problems(text, r) + (["invented number"] if invented_numbers(text, r["messages"]) else []) + ([] if text else ["empty"])


def score(model: str, part: str) -> list[dict]:
    rows = []
    for line in (OUT / f"{part}.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        start = time.time()
        text = ask(model, r["messages"])
        rows.append({"part": part, "intent": r["intent"], "outcome": r["outcome"], "question": r["messages"][-1]["content"], "answer": text, "errors": errors(text, r), "seconds": round(time.time() - start, 2)})
    return rows


def rescore(model: str) -> list[dict]:
    """Apply the current checks to the saved answers, without asking again."""
    prompts = [json.loads(line) for part in PARTS for line in (OUT / f"{part}.jsonl").read_text(encoding="utf-8").splitlines()]
    rows = [json.loads(line) for line in (OUT / f"answers_{model.replace(':', '-')}.jsonl").read_text(encoding="utf-8").splitlines()]
    for r, q in zip(rows, prompts, strict=True):
        assert r["question"] == q["messages"][-1]["content"]
        r["errors"] = errors(r["answer"], q)
    return rows


def main() -> None:
    path = OUT / "evaluation.json"
    summary = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    again = "--rescore" in sys.argv
    for model in [a for a in sys.argv[1:] if a != "--rescore"]:
        if not again:
            ask(model, [{"role": "user", "content": "Hello"}])  # load it first, so that loading is not timed
        rows = rescore(model) if again else [r for part in PARTS for r in score(model, part)]
        name = model.replace(":", "-")
        (OUT / f"answers_{name}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        summary[model] = {}
        for part in PARTS:
            own = [r for r in rows if r["part"] == part]
            summary[model][part] = {"questions": len(own), "without_error": sum(not r["errors"] for r in own), "errors": dict(Counter(e for r in own for e in r["errors"]).most_common()),
                                    "median_seconds": sorted(r["seconds"] for r in own)[len(own) // 2], "mean_words": round(sum(len(r["answer"].split()) for r in own) / len(own), 1)}
        print(model, json.dumps(summary[model], indent=1), flush=True)
        path.write_text(json.dumps(summary, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
