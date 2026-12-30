# Analysis plan

Written before any judge was run on test data. Changes afterwards are listed at the bottom.

## Question
How far can an LLM judge be trusted to decide whether a RAG answer contains a hallucination?

## Data
RAGTruth (MIT), human span annotations. Test split: 2,700 responses, 450 sources, 6 generators,
3 tasks. A response is positive if it has at least one annotated span.

## Judges
Local open models, one fixed prompt, score = P(Yes) / (P(Yes) + P(No)) at the first output token.
- Qwen2.5-7B-Instruct (no generator in RAGTruth from this family)
- Mistral-7B-Instruct v0.3 (same family as one generator)
- Llama-3.2-3B-Instruct (same vendor family as three generators; smaller)
- Baseline without a model: share of numbers and capitalised words in the answer absent from the source.

## Calibration and test
600 train-split responses (100 sources, stratified by task) choose each judge's threshold (max F1).
The test split is scored once. The prompt is not tuned on test data.

## Metrics
1. Ranking: AUROC. At the calibrated threshold: precision, recall, F1, Cohen's kappa.
   By task and by generator.
2. Hallucination rate per generator: the raw judge rate against the human rate. Does the judge
   order the generators correctly? Can a small human-labelled sample correct the estimate
   (prediction-powered inference), for 25 to 200 labelled sources?
3. Ensemble: mean score of the three judges against the best single judge (best chosen on calibration).
4. Self-preference: for Mistral-generated answers, is the Mistral judge's miss rate higher than the
   other judges', relative to the same gap on other generators? Same for Llama.

Intervals: 95% bootstrap, resampling sources (the six answers to one source are not independent).

## Changes
- Scoring reuses the KV cache over the prompt prefix shared by answers to one source. Against
  scoring each prompt from scratch, the largest score difference was 0.008 (Llama, 30 items) and
  0.004 (Qwen and Mistral, 24 items each).
- The MLX buffer cache is capped at 1 GB (memory only).
- Added after seeing the results: a "task only" baseline, the mean within-task AUROC, and the
  heuristic in the by-task and by-generator tables.
