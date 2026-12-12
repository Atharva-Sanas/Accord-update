"""Publication-grade comparison & benchmark graphs for SafeBuild New (PAL-TF)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INK = "#14202b"
NAVY = "#1d4e89"
TEAL = "#0f7b6c"
AMBER = "#c87d00"
RED = "#a4243b"
SLATE = "#6b7a89"


def _style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.edgecolor": "#cfd7e0",
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "text.color": INK,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def grouped_bar(
    series: dict[str, dict[str, float]],
    title: str,
    ylabel: str,
    path: Path,
    colors: list[str] | None = None,
    ylim: tuple[float, float] = (0.0, 1.0),
):
    _style()
    labels = list(next(iter(series.values())).keys())
    names = list(series.keys())
    palette = colors or [SLATE, AMBER, NAVY, TEAL, RED]
    x = np.arange(len(labels))
    width = 0.8 / max(len(names), 1)
    fig, ax = plt.subplots(figsize=(9.8, 4.8))
    for i, name in enumerate(names):
        vals = [series[name][lab] for lab in labels]
        bars = ax.bar(x + i * width, vals, width=width, label=name, color=palette[i % len(palette)])
        for bar, val in zip(bars, vals):
            if val > 0.01:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    val + 0.015,
                    f"{val:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )
    ax.set_xticks(x + width * (len(names) - 1) / 2, labels, rotation=28, ha="right")
    ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(frameon=False, loc="upper right")
    _save(fig, path)


def active_learning_curve(ner_rounds: list[dict], re_rounds: list[dict], path: Path):
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))

    r_ner = [r["round"] for r in ner_rounds]
    axes[0].plot(r_ner, [r["val_f1"] for r in ner_rounds], marker="o", lw=2.2, color=NAVY, label="Validation Micro-F1")
    axes[0].plot(r_ner, [r["test_f1"] for r in ner_rounds], marker="s", lw=2.2, color=TEAL, label="Untouched Test Micro-F1")
    axes[0].set_title("PAL-TF Active Learning: BERT+BiLSTM+CRF (NER)")
    axes[0].set_xlabel("Active Learning Round (0 = Initial Seed)")
    axes[0].set_ylabel("Exact-Span Micro-F1")
    axes[0].set_xticks(r_ner)
    axes[0].set_ylim(0, 1.0)
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=False)

    r_re = [r["round"] for r in re_rounds]
    axes[1].plot(r_re, [r["val_f1"] for r in re_rounds], marker="o", lw=2.2, color=NAVY, label="Validation Macro-F1")
    axes[1].plot(r_re, [r["test_f1"] for r in re_rounds], marker="s", lw=2.2, color=TEAL, label="Untouched Test Macro-F1")
    axes[1].set_title("PAL-TF Active Learning: BERT Entity-Marker (RE)")
    axes[1].set_xlabel("Active Learning Round (0 = Initial Seed)")
    axes[1].set_ylabel("Relation Macro-F1")
    axes[1].set_xticks(r_re)
    axes[1].set_ylim(0, 1.0)
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(frameon=False)

    _save(fig, path)


def confidence_buckets_chart(ner_rounds: list[dict], re_rounds: list[dict], path: Path):
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.4))
    for ax, rounds, title in (
        (axes[0], ner_rounds, "NER Pool Confidence Buckets"),
        (axes[1], re_rounds, "Relation Pool Confidence Buckets"),
    ):
        labels = [f"R{r['round']}" for r in rounds]
        highs = np.array([r["confidence_buckets"]["High"] for r in rounds], dtype=float)
        meds = np.array([r["confidence_buckets"]["Medium"] for r in rounds], dtype=float)
        lows = np.array([r["confidence_buckets"]["Low"] for r in rounds], dtype=float)
        totals = np.maximum(highs + meds + lows, 1.0)
        hp, mp, lp = 100 * highs / totals, 100 * meds / totals, 100 * lows / totals
        x = np.arange(len(labels))
        ax.bar(x, hp, label="High (>=85%)", color=TEAL)
        ax.bar(x, mp, bottom=hp, label="Medium (60-84%)", color=AMBER)
        ax.bar(x, lp, bottom=hp + mp, label="Low (<60%)", color=RED)
        ax.set_xticks(x, labels)
        ax.set_ylim(0, 100)
        ax.set_ylabel("Share of Unlabelled Pool (%)")
        ax.set_title(title)
        ax.legend(frameon=False, loc="upper right")
    _save(fig, path)


def confusion_heatmap(matrix: list[list[int]], labels: list[str], title: str, path: Path):
    _style()
    data = np.asarray(matrix, dtype=float)
    w = max(7.0, 0.58 * len(labels) + 2.8)
    fig, ax = plt.subplots(figsize=(w, w * 0.82))
    im = ax.imshow(data, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, rotation=38, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Gold")
    ax.set_title(title)
    thresh = data.max() * 0.55 if data.size else 0
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            val = int(data[i, j])
            if val > 0:
                ax.text(
                    j,
                    i,
                    str(val),
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if val > thresh else INK,
                )
    fig.colorbar(im, ax=ax, fraction=0.046)
    _save(fig, path)


def ci_comparison_chart(rows: list[dict], path: Path):
    """Compare Previous vs New 95% bootstrap intervals."""
    _style()
    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    y = np.arange(len(rows))
    for i, row in enumerate(rows):
        color = TEAL if "New" in row["name"] else SLATE
        ax.plot([row["low"], row["high"]], [i, i], color=color, lw=2.8)
        ax.plot(row["point"], i, "o", color=color, markersize=7)
        ax.text(row["high"] + 0.015, i, f"{row['point']:.3f}", va="center", fontsize=9)
    ax.set_yticks(y, [r["name"] for r in rows])
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Score with 95% Bootstrap Confidence Interval")
    ax.set_title("Previous SafeBuild Standards vs SafeBuild New (PAL-TF)")
    ax.grid(axis="x", alpha=0.25)
    _save(fig, path)


def rule_validation_chart(check_rates: dict[str, float], path: Path):
    _style()
    labels = list(check_rates.keys())
    vals = [100.0 * check_rates[k] for k in labels]
    fig, ax = plt.subplots(figsize=(8.8, 4.4))
    bars = ax.barh(labels[::-1], vals[::-1], color=NAVY)
    for bar, v in zip(bars, vals[::-1]):
        ax.text(min(v + 1.5, 96), bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", fontsize=9)
    ax.set_xlim(0, 108)
    ax.set_xlabel("Constraint Pass Rate (%)")
    ax.set_title("Improvement 4: Hybrid Rule-Based Constraint Validation on Held-Out Rules")
    _save(fig, path)
