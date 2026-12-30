"""Score answers with a local model through MLX: one forward pass, no free-text parsing."""

import argparse
import json
import time
from collections import defaultdict

from .data import ROOT, build_prompt, calibration_sample, load

JUDGES = {
    "qwen": "mlx-community/Qwen2.5-7B-Instruct-4bit",
    "mistral": "mlx-community/Mistral-7B-Instruct-v0.3-4bit",
    "llama": "mlx-community/Llama-3.2-3B-Instruct-4bit",
}
SCORES = ROOT / "reports" / "scores"
# The Llama 3.2 chat template writes "Today Date" into the system prompt, which would make its scores depend on
# the day of the run. The committed scores were produced around this date. Other templates ignore the value.
TEMPLATE_DATE = "30 Dec 2026"


def token_ids(tokenizer, words):
    ids = set()
    for word in words:
        encoded = tokenizer.encode(word, add_special_tokens=False)
        if len(encoded) == 1:
            ids.add(encoded[0])
    if not ids:
        raise ValueError(f"no single-token spelling among {words}")
    return sorted(ids)


class PrefixScorer:
    """P(yes) and P(no) for the next token, reusing the KV cache over a shared prompt prefix."""

    def __init__(self, model, yes, no):
        self.model, self.yes, self.no = model, yes, no
        self.prefix, self.cache = [], None

    def set_prefix(self, prefix):
        import mlx.core as mx
        from mlx_lm.models.cache import make_prompt_cache

        self.prefix, self.cache = list(prefix), make_prompt_cache(self.model)
        for i in range(0, len(prefix), 512):
            self.model(mx.array(prefix[i : i + 512])[None], cache=self.cache)
            mx.eval([c.state for c in self.cache])

    def __call__(self, tokens):
        import mlx.core as mx
        from mlx_lm.models.cache import trim_prompt_cache

        assert tokens[: len(self.prefix)] == self.prefix
        suffix = tokens[len(self.prefix) :]
        logits = self.model(mx.array(suffix)[None], cache=self.cache)[0, -1].astype(mx.float32)
        probs = mx.softmax(logits)
        p_yes, p_no = probs[self.yes].sum().item(), probs[self.no].sum().item()
        trim_prompt_cache(self.cache, len(suffix))
        return p_yes, p_no


def common_prefix(sequences):
    """Longest shared prefix, always leaving at least one token of every sequence to process."""
    n = min(len(s) for s in sequences) - 1
    first = sequences[0]
    for other in sequences[1:]:
        i = 0
        while i < n and other[i] == first[i]:
            i += 1
        n = i
    return first[:n]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("judge", choices=JUDGES)
    parser.add_argument("--limit", type=int, help="calibration rows only, for a smoke run")
    args = parser.parse_args()

    import mlx.core as mx
    from huggingface_hub import snapshot_download
    from mlx_lm import load as load_model

    # MLX keeps freed buffers for reuse; with varying prompt lengths that reached 10 GB.
    mx.set_cache_limit(10**9)
    repo = JUDGES[args.judge]
    path = snapshot_download(repo)
    revision = path.rstrip("/").split("/")[-1]
    model, tokenizer = load_model(path)
    yes = mx.array(token_ids(tokenizer, ["Yes", " Yes", "yes", "YES"]))
    no = mx.array(token_ids(tokenizer, ["No", " No", "no", "NO"]))

    rows = load()
    todo = calibration_sample(rows) + [r for r in rows if r["split"] == "test"]
    if args.limit:
        todo = todo[: args.limit]
    SCORES.mkdir(parents=True, exist_ok=True)
    out = SCORES / f"{args.judge}.jsonl"
    done = set()
    if out.exists():
        done = {json.loads(line)["id"] for line in out.read_text().splitlines()}

    scorer = PrefixScorer(model, yes, no)
    by_source = defaultdict(list)
    for row in todo:
        if row["id"] not in done:
            by_source[row["source_id"]].append(row)
    pending = sum(map(len, by_source.values()))
    start, scored = time.time(), 0
    with out.open("a") as f:
        for group in by_source.values():
            encoded = [
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": build_prompt(row)}], add_generation_prompt=True,
                    date_string=TEMPLATE_DATE,
                )
                for row in group
            ]
            scorer.set_prefix(common_prefix(encoded))
            for row, tokens in zip(group, encoded):
                p_yes, p_no = scorer(tokens)
                f.write(json.dumps({
                    "id": row["id"],
                    "score": p_yes / (p_yes + p_no),
                    "mass": p_yes + p_no,
                    "tokens": len(tokens),
                    "revision": revision,
                }) + "\n")
                f.flush()
                scored += 1
                if scored % 100 == 0:
                    rate = (time.time() - start) / scored
                    print(f"{args.judge}: {scored}/{pending}, {rate:.2f}s per item", flush=True)
    print(f"{args.judge}: done, {len(todo)} items")


if __name__ == "__main__":
    main()
