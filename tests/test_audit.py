import numpy as np

from judge_audit.data import build_prompt, calibration_sample, heuristic_score
from judge_audit.judge import common_prefix, token_ids
from judge_audit.metrics import best_threshold, classification, cluster_bootstrap, ppi_mean


def rows():
    return [
        {"id": f"{t}{i}{g}", "source_id": f"{t}{i}", "split": "train", "task": t}
        for t in ("QA", "Summary", "Data2txt") for i in range(50) for g in range(6)
    ]


def test_calibration_sample_takes_whole_sources_across_tasks():
    sample = calibration_sample(rows(), n_sources=10)
    assert len(sample) == 60
    assert len({r["source_id"] for r in sample}) == 10
    assert {r["task"] for r in sample} == {"QA", "Summary", "Data2txt"}
    assert sample == calibration_sample(rows(), n_sources=10)


def test_prompt_never_carries_the_label():
    row = {"request": "R", "answer": "A", "label": 1}
    assert build_prompt(row) == build_prompt({**row, "label": 0})


def test_heuristic_flags_an_invented_number():
    assert heuristic_score({"request": "It opened in 1990.", "answer": "it opened in 1990."}) == 0
    assert heuristic_score({"request": "It opened in 1990.", "answer": "it opened in 2001."}) == 1


def test_common_prefix_leaves_a_token_to_score():
    assert common_prefix([[1, 2, 3], [1, 2, 4]]) == [1, 2]
    assert common_prefix([[1, 2, 3], [1, 2, 3]]) == [1, 2]


def test_token_ids_skips_multi_token_spellings():
    class Tokenizer:
        def encode(self, word, add_special_tokens):
            return [7] if word == "Yes" else [1, 2]

    assert token_ids(Tokenizer(), ["Yes", "yes"]) == [7]


def test_threshold_and_classification():
    y, score = [0, 0, 1, 1], [0.1, 0.4, 0.6, 0.9]
    t = best_threshold(y, score)
    assert classification(y, np.array(score) >= t)["f1"] == 1


def test_bootstrap_resamples_whole_clusters():
    clusters = np.repeat(np.arange(20), 3)
    low, high = cluster_bootstrap(clusters, lambda i: len(i), n=50)
    assert low == high == 60


def test_ppi_removes_the_bias_of_a_shifted_judge():
    rng = np.random.default_rng(0)
    estimates, raw = [], []
    for _ in range(300):
        y = rng.binomial(1, 0.3, 2000)
        score = np.clip(0.6 * y + 0.3 + rng.normal(0, 0.1, 2000), 0, 1)
        estimates.append(ppi_mean(y[:100], score[:100], score[100:]))
        raw.append(score.mean())
    assert abs(np.mean(estimates) - 0.3) < 0.01
    assert abs(np.mean(raw) - 0.3) > 0.1


def test_ppi_falls_back_to_labels_when_the_judge_is_constant():
    assert ppi_mean([0, 1, 1, 1], [0.5] * 4, [0.5] * 10) == 0.75
