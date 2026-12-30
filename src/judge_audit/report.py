"""Turn the cached judge scores into the tables and figures of the analysis plan."""

from itertools import combinations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .data import ROOT, TASKS, calibration_sample, heuristic_score, load
from .judge import JUDGES, SCORES
from .metrics import best_threshold, classification, cluster_bootstrap, ppi_mean

REPORTS = ROOT / "reports"
OWN_FAMILY = {"mistral": "mistral", "llama": "llama-2"}
BUDGETS = (25, 50, 100, 200)


def frame() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = load()
    keep = ["id", "source_id", "task", "generator", "label", "implicit_only"]

    def table(subset):
        df = pd.DataFrame(subset)
        df["heuristic"] = [heuristic_score(r) for r in subset]
        df = df[keep + ["heuristic"]]
        for judge in JUDGES:
            scores = pd.read_json(SCORES / f"{judge}.jsonl", lines=True, dtype={"id": str})
            df = df.merge(scores[["id", "score"]].rename(columns={"score": judge}), on="id",
                          how="left", validate="one_to_one")
            missing = int(df[judge].isna().sum())
            if missing:
                raise SystemExit(f"{judge}: {missing} rows not scored yet")
        df["ensemble"] = df[list(JUDGES)].mean(axis=1)
        return df.reset_index(drop=True)

    test = table([r for r in rows if r["split"] == "test"])
    return table(calibration_sample(rows)), test


def headline(cal, test, thresholds) -> pd.DataFrame:
    out = []
    for name in [*JUDGES, "ensemble", "heuristic", "task only"]:
        y, score = test.label.to_numpy(), test[name].to_numpy()
        pred = score >= thresholds[name]
        task = test.task.to_numpy()

        def stat(i, y=y, score=score, pred=pred, task=task):
            c = classification(y[i], pred[i])
            within = np.mean([roc_auc_score(y[i][task[i] == t], score[i][task[i] == t])
                              for t in TASKS])
            return [roc_auc_score(y[i], score[i]), within,
                    c["precision"], c["recall"], c["f1"], c["kappa"]]

        point = stat(np.arange(len(y)))
        low, high = cluster_bootstrap(test.source_id, stat)
        row = {"judge": name, "threshold": round(thresholds[name], 3),
               "calibration AUROC": f"{roc_auc_score(cal.label, cal[name]):.3f}"}
        for metric, p, lo, hi in zip(["AUROC", "within-task AUROC", "precision", "recall", "F1", "kappa"],
                                     point, low, high):
            row[metric] = f"{p:.2f} [{lo:.2f}, {hi:.2f}]"
        out.append(row)
    always = classification(test.label, np.ones(len(test)))
    out.append({"judge": "always yes", "precision": f"{always['precision']:.2f}",
                "recall": "1.00", "F1": f"{always['f1']:.2f}", "kappa": "0.00", "AUROC": "0.50",
                "within-task AUROC": "0.50"})
    return pd.DataFrame(out).astype(object).fillna("")


def slices(test, thresholds, by: str) -> pd.DataFrame:
    out = []
    for value, g in test.groupby(by):
        row = {by: value, "n": len(g), "human rate": round(g.label.mean(), 2)}
        for name in [*JUDGES, "ensemble", "heuristic"]:
            c = classification(g.label, g[name] >= thresholds[name])
            auroc = roc_auc_score(g.label, g[name])
            row[name] = f"{auroc:.2f} / {c['precision']:.2f} / {c['recall']:.2f}"
        out.append(row)
    return pd.DataFrame(out)


def ensemble_gain(test, thresholds, best: str) -> str:
    y = test.label.to_numpy()

    def stat(i):
        return roc_auc_score(y[i], test.ensemble.to_numpy()[i]) - roc_auc_score(
            y[i], test[best].to_numpy()[i])

    low, high = cluster_bootstrap(test.source_id, stat)
    return (f"Ensemble minus {best} (the best single judge on calibration), AUROC: "
            f"{stat(np.arange(len(y))):+.3f} [{low:+.3f}, {high:+.3f}]")


def self_preference(test, thresholds) -> pd.DataFrame:
    """Extra misses of a judge on its own family, net of its miss rate elsewhere."""
    y = test.label.to_numpy().astype(bool)
    missed = {j: y & (test[j].to_numpy() < thresholds[j]) for j in JUDGES}
    out = []
    for judge, family in OWN_FAMILY.items():
        own = test.generator.str.startswith(family).to_numpy()
        others = [j for j in JUDGES if j != judge]
        excess = missed[judge].astype(float) - np.mean([missed[o] for o in others], axis=0)

        def stat(i, own=own, excess=excess):
            pos = y[i]
            return excess[i][pos & own[i]].mean() - excess[i][pos & ~own[i]].mean()

        low, high = cluster_bootstrap(test.source_id, stat)
        out.append({"judge": judge, "own-family generators": family,
                    "extra miss rate": f"{stat(np.arange(len(y))):+.3f} [{low:+.3f}, {high:+.3f}]"})
    return pd.DataFrame(out)


def raw_rates(test, thresholds) -> pd.DataFrame:
    df = test.assign(**{f"{j} rate": test[j] >= thresholds[j] for j in [*JUDGES, "ensemble"]})
    cols = ["label"] + [f"{j} rate" for j in [*JUDGES, "ensemble"]]
    table = df.groupby("generator")[cols].mean().rename(columns={"label": "human rate"})
    return table.sort_values("human rate").round(3).reset_index()


def label_budget(test, thresholds, judge: str, draws: int = 1000, seed: int = 0) -> pd.DataFrame:
    """Error of each way of estimating a generator's hallucination rate from n labelled sources."""
    rng = np.random.default_rng(seed)
    wide = test.pivot(index="source_id", columns="generator", values=["label", judge])
    y = wide["label"].to_numpy(float)
    score = wide[judge].to_numpy(float)
    truth = y.mean(axis=0)
    pairs = [(a, b) for a, b in combinations(range(len(truth)), 2) if truth[a] != truth[b]]

    def summarise(estimates):
        estimates = np.asarray(estimates)
        rmse = np.sqrt(((estimates - truth) ** 2).mean())
        ordered = np.mean([
            (np.sign(estimates[:, a] - estimates[:, b]) == np.sign(truth[a] - truth[b])).mean()
            for a, b in pairs
        ])
        return rmse, ordered

    raw = (score >= thresholds[judge]).mean(axis=0)
    out = []
    for n in BUDGETS:
        human, assisted = [], []
        for _ in range(draws):
            order = rng.permutation(len(y))
            lab, rest = order[:n], order[n:]
            human.append(y[lab].mean(axis=0))
            assisted.append([ppi_mean(y[lab, g], score[lab, g], score[rest, g])
                             for g in range(y.shape[1])])
        for method, estimates in [("judge only", [raw]), ("human labels only", human),
                                  ("judge + human labels", assisted)]:
            rmse, ordered = summarise(estimates)
            out.append({"labelled sources": n, "method": method, "rmse": rmse,
                        "pairs ordered correctly": ordered})
    return pd.DataFrame(out)


def figures(test, rates, budget, thresholds):
    out = REPORTS / "figures"
    out.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(rates))
    series = ["human rate"] + [f"{j} rate" for j in JUDGES]
    for i, column in enumerate(series):
        ax.bar(x + (i - 1.5) * 0.2, rates[column], 0.2, label=column.replace(" rate", ""),
               color="black" if column == "human rate" else None)
    ax.set_xticks(x, rates.generator, rotation=20, ha="right")
    ax.set_ylabel("share of answers flagged")
    ax.set_title("Hallucination rate per generator: human annotators and judges")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "rates.png", dpi=150)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    for method, g in budget.groupby("method", sort=False):
        ax.plot(g["labelled sources"], g.rmse, marker="o", label=method)
    ax.set_xlabel("human-labelled sources (answers per generator)")
    ax.set_ylabel("RMSE of the estimated rate")
    ax.set_ylim(0)
    ax.set_title("Error in a generator's hallucination rate")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "label_budget.png", dpi=150)
    plt.close("all")


def md(df: pd.DataFrame) -> str:
    cells = [[f"{v:.3f}" if isinstance(v, float) else str(v) for v in row] for row in df.values]
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    return "\n".join(lines + ["| " + " | ".join(row) + " |" for row in cells])


def main():
    cal, test = frame()
    # Added after the first results: how far knowing the task alone gets on pooled metrics.
    rate = cal.groupby("task").label.mean()
    cal, test = (df.assign(**{"task only": df.task.map(rate)}) for df in (cal, test))
    names = [*JUDGES, "ensemble", "heuristic", "task only"]
    thresholds = {n: best_threshold(cal.label, cal[n]) for n in names}
    best = max(JUDGES, key=lambda j: roc_auc_score(cal.label, cal[j]))
    rates = raw_rates(test, thresholds)
    budget = label_budget(test, thresholds, best)
    strict = test[~test.implicit_only]
    figures(test, rates, budget, thresholds)
    parts = [
        "# Results",
        "Generated by `python -m judge_audit.report`. Intervals are 95%, resampling sources.",
        "## Agreement with human annotators (test split)", md(headline(cal, test, thresholds)),
        "## By task: AUROC / precision / recall", md(slices(test, thresholds, "task")),
        "## By generator: AUROC / precision / recall", md(slices(test, thresholds, "generator")),
        "## Ensemble", ensemble_gain(test, thresholds, best),
        "## Self-preference", md(self_preference(test, thresholds)),
        "## Raw judge rate per generator", md(rates),
        f"## Estimating the rate with a label budget (judge: {best})", md(budget),
        "## Sensitivity: without positives that rest only on 'implicitly true' spans",
        md(headline(cal[~cal.implicit_only], strict.reset_index(drop=True), thresholds)),
    ]
    (REPORTS / "results.md").write_text("\n\n".join(parts) + "\n")
    print("\n\n".join(parts))


if __name__ == "__main__":
    main()
