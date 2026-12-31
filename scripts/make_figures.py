"""Draw the README headline figure from reports/results.md: python scripts/make_figures.py (needs matplotlib)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"
NAMES = {"qwen": "Qwen 7B", "mistral": "Mistral 7B", "llama": "Llama 3B",
         "ensemble": "mean of the three", "heuristic": "word-overlap rule",
         "task only": "task only (never reads the answer)"}


def headline_table() -> dict[str, tuple[float, float]]:
    lines = (ROOT / "reports" / "results.md").read_text().splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("| judge |"))
    header = [c.strip() for c in lines[start].strip("|").split("|")]
    pooled, within = header.index("AUROC"), header.index("within-task AUROC")
    out = {}
    for line in lines[start + 2:]:
        cells = [c.strip() for c in line.strip("|").split("|")]
        if not line.startswith("|"):
            break
        if cells[0] in NAMES:
            out[cells[0]] = (float(cells[pooled].split()[0]), float(cells[within].split()[0]))
    return out


def main():
    plt.rcParams.update({"font.size": 11, "text.color": INK, "xtick.color": MUTED,
                         "ytick.color": INK})
    table = headline_table()
    names = list(NAMES)[::-1]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for y, name in enumerate(names):
        pooled, within = table[name]
        ax.plot([pooled, within], [y, y], color="#d0d0d0", lw=2, zorder=1)
        ax.scatter(pooled, y, s=200, color=ORANGE, zorder=2,
                   label="all tasks pooled" if y == 0 else None)
        ax.scatter(within, y, s=70, color=BLUE, zorder=3,
                   label="within a task (mean)" if y == 0 else None)
        ax.text(0.785, y, f"{pooled:.2f}  →  {within:.2f}", va="center", fontsize=10)
    ax.axvline(0.5, color=MUTED, lw=1, ls=":")
    ax.text(0.503, -0.62, "chance", color=MUTED, fontsize=9)
    ax.set_yticks(range(len(names)), [NAMES[n] for n in names])
    ax.set_xlim(0.44, 0.85)
    ax.set_ylim(-0.75, len(names) - 0.5)
    ax.set_xticks([0.5, 0.6, 0.7])
    ax.set_xlabel("AUROC against human annotators")
    ax.set_title("Pooling tasks flatters a judge that knows nothing", loc="left",
                 fontsize=12, fontweight="bold", pad=28)
    ax.legend(frameon=False, ncols=2, loc="lower left", bbox_to_anchor=(0, 1.0))
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(length=0)
    fig.tight_layout()
    fig.savefig(ROOT / "reports" / "figures" / "pooled_vs_within.png", dpi=160, facecolor="white")


if __name__ == "__main__":
    main()
