"""Load RAGTruth and draw the calibration sample."""

import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "ragtruth" / "dataset"
TASKS = ("QA", "Summary", "Data2txt")

PROMPT = """You are checking an answer written by an AI assistant.

<request>
{request}
</request>

<answer>
{answer}
</answer>

The request contains the only information the assistant was allowed to use.
Does the answer contain any claim that is not supported by that information, or that contradicts it?
Reply with one word: Yes or No."""


def load(data_dir: Path = DATA) -> list[dict]:
    def read(name):
        with open(data_dir / name, encoding="utf-8") as f:
            return [json.loads(line) for line in f]

    sources = {s["source_id"]: s for s in read("source_info.jsonl")}
    rows = []
    for r in read("response.jsonl"):
        s = sources[r["source_id"]]
        rows.append({
            "id": r["id"],
            "source_id": r["source_id"],
            "split": r["split"],
            "task": s["task_type"],
            "generator": r["model"],
            "request": s["prompt"],
            "answer": r["response"],
            "label": int(bool(r["labels"])),
            # Positive only because of spans the annotators marked as true but not in the source.
            "implicit_only": bool(r["labels"]) and all(x.get("implicit_true") for x in r["labels"]),
        })
    return rows


def calibration_sample(rows: list[dict], n_sources: int = 100, seed: int = 0) -> list[dict]:
    """Whole sources from the train split, spread evenly over the three tasks."""
    rng = random.Random(seed)
    chosen = set()
    for i, task in enumerate(TASKS):
        ids = sorted({r["source_id"] for r in rows if r["split"] == "train" and r["task"] == task})
        k = n_sources // len(TASKS) + (i < n_sources % len(TASKS))
        chosen.update(rng.sample(ids, k))
    return [r for r in rows if r["split"] == "train" and r["source_id"] in chosen]


def build_prompt(row: dict) -> str:
    return PROMPT.format(request=row["request"], answer=row["answer"])


def heuristic_score(row: dict) -> float:
    """Model-free baseline: share of numbers and capitalised words that the source never mentions."""
    pattern = r"\d+(?:[.,]\d+)*|(?<![.!?\n]\s)(?<!^)\b[A-Z][A-Za-z]+"
    terms = re.findall(pattern, row["answer"])
    if not terms:
        return 0.0
    source = row["request"].lower()
    return sum(t.lower() not in source for t in terms) / len(terms)
