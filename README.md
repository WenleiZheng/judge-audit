# judge-audit

[![ci](https://github.com/WenleiZheng/judge-audit/actions/workflows/ci.yml/badge.svg)](https://github.com/WenleiZheng/judge-audit/actions/workflows/ci.yml)

Can an LLM judge be trusted to say whether a RAG answer is hallucinated? This audits three small
open judges against human annotations on [RAGTruth](https://github.com/ParticleMedia/RAGTruth):
2,700 test responses to 450 sources, from six generators, across question answering,
summarisation and data-to-text. (Kappa below is agreement with the annotators beyond chance: 0 is none, 1 is full.)

**For these judges and this prompt, no.** Their hallucination rates are far from the human rates, and a
"judge" that never reads the answer, only which task it belongs to, gets the same pooled AUROC as the best one.

![AUROC of each judge pooled over tasks and within a task](reports/figures/pooled_vs_within.png)

## In 30 seconds

| | |
|---|---|
| **Problem** | Can an LLM judge's hallucination rate be trusted? |
| **Approach** | Compare three local judges with human annotations on 2,700 RAG answers, against baselines that use no model. |
| **Finding** | A baseline that never reads the answer scores 0.73 pooled, the same as the best pooled judge. Within a task it is at chance. |
| **Limit** | Small quantised judges and one prompt; nothing here about larger judges. |

## Results

Test split, 95% intervals from resampling sources. Thresholds were chosen on 600 separate
train-split responses (max F1).

| judge | AUROC, pooled | AUROC, within task | precision | recall | kappa |
|---|---|---|---|---|---|
| Qwen2.5-7B-Instruct | 0.68 | **0.68** | 0.42 | 0.79 | 0.16 |
| Mistral-7B-Instruct v0.3 | 0.47 | 0.56 | 0.35 | 1.00 | 0.00 |
| Llama-3.2-3B-Instruct | 0.73 | 0.58 | 0.44 | 0.82 | 0.21 |
| mean of the three | 0.68 | 0.65 | 0.39 | 0.97 | 0.11 |
| word-overlap rule, no model | 0.68 | 0.63 | 0.55 | 0.62 | 0.34 |
| task only, never reads the answer | 0.73 | 0.50 | 0.35 | 1.00 | 0.00 |

Full tables with intervals, by task and by generator: [reports/results.md](reports/results.md).

**The pooled score misleads.** Annotators found hallucinations in 64% of data-to-text answers, 18%
of QA answers and 23% of summaries. A "judge" that only knows the task reaches the same pooled
AUROC as Llama (0.73). Within a task, Llama drops to 0.58 and the ranking of judges changes.

**Raw judge rates are not hallucination rates.** Annotators flagged 9% of GPT-4 answers; at its
calibrated threshold Qwen flags 53%, Llama 61% and Mistral 100%.

![Hallucination rate per generator](reports/figures/rates.png)

**A small set of human labels does much better than the judge, and the judge adds little to it.**
Error in a generator's hallucination rate, using Qwen (the best judge on calibration):

| human-labelled sources | judge only | human labels only | judge + human labels |
|---|---|---|---|
| 25 | 0.325 | 0.086 | 0.085 |
| 50 | 0.325 | 0.058 | 0.057 |
| 100 | 0.325 | 0.039 | 0.038 |
| 200 | 0.325 | 0.023 | 0.022 |

(RMSE against the rate on all 450 sources. The combination is power-tuned prediction-powered
inference, Angelopoulos et al., 2023.) Labelled sources are drawn from those same 450, so at 200
the error is smaller than it would be for a new population.

![Error against labelling budget](reports/figures/label_budget.png)

**Averaging the judges did not help.** The mean of the three, minus Qwen alone: +0.006 pooled
AUROC [-0.010, +0.023].

**No evidence of self-preference.** Llama's extra miss rate on Llama-2 answers is +0.012
[-0.042, +0.062]. The Mistral figure (-0.054 [-0.093, -0.013]) says nothing, because that judge flags nearly
everything.

A rule that counts numbers and capitalised words absent from the source agrees with annotators
better (kappa 0.34) than any of the judges at their thresholds.

## Method

```mermaid
flowchart LR
    C[600 train-split responses] --> T[threshold per judge, max F1]
    S[committed scores, reports/scores/] --> M[metrics and bootstrap intervals]
    T --> M
    H[human annotations] --> M
```

- [PLAN.md](PLAN.md) was written before any judge ran on test data. Its "Changes" section lists
  what was added afterwards, including the task-only baseline and within-task AUROC.
- A judge's score is P(Yes) / (P(Yes) + P(No)) at the first output token, so there is no free text
  to parse.
- The six answers to a source share a prompt prefix, whose KV cache is computed once. Scores match
  from-scratch scoring to within about 0.015 on the samples checked.
- Reproducibility check on 36 test responses per judge: re-scoring gave the committed Qwen and Mistral scores
  exactly. Llama 3.2's chat template inserts the current date into the prompt, so a re-run one day later moved its
  scores by up to 0.026; with the date fixed (now the case in `judge.py`) the difference is at most 0.008.

## Design decisions

- **The analysis plan came first.** Questions and metrics were written down before any test score existed; later
  additions are listed as changes.
- **One forward pass, no free text.** The score is the probability of "Yes" against "No", so there is no parser to
  fail and a threshold can be chosen on separate data.
- **Intervals resample sources, not answers**, because the six answers to one source are not independent.
- **Baselines that use no model** (word overlap, task only) show how much of a score the judge actually earns.

## Limits

- Three small, 4-bit quantised local models and one prompt that was not tuned. The results say
  nothing about larger judges or better prompts.
- Thresholds maximise F1, not agreement in rate. With 35% positives, that favours flagging often, so part of the gap
  between raw judge rates and human rates comes from this choice. AUROC does not depend on it.
- One dataset, and its annotators are the reference; they were not re-checked.
- The word-overlap rule is a baseline, not a proposed detector.

## Run it

Needs [uv](https://docs.astral.sh/uv/). Scoring needs an Apple Silicon Mac (MLX) and downloads
about 10 GB of models; it took most of a day on a 16 GB laptop and resumes if interrupted. The
scores are committed, so the report can be rebuilt without it.

```sh
make data     # clone RAGTruth at a pinned commit and check file hashes
make report   # tables and figures from reports/scores/
make score    # optional: score again (delete reports/scores/ first)
make test
```

RAGTruth is MIT-licensed and is downloaded, not redistributed here.
