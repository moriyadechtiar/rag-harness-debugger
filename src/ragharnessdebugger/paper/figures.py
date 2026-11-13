"""Fig. 3 and Fig. 4, drawn from the verified numeric tables."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter

from ..artifacts import IntegrityError
from .tables import ORDER, SIG

GREY, BLUE = "#c5cbd0", "#2878a5"
OUTCOME_COLORS = [GREY, "#8064a2", "#d58d45", "#389a90", "#6b7882", "#dedfe2", BLUE]
# Column in the verified table -> legend entry in Fig. 3.
OUTCOME_LEGEND = {
    "no valid correct candidate": "No valid correct candidate",
    "missed: vetoed": "Vetoed",
    "missed: another label selected": "Other label chosen",
    "missed: unresolved or deferred": "Unresolved or deferred",
    "missed: gate closed": "Reading gate closed",
    "missed: other path": "Other path",
    "repaired": "Repaired",
}
MARKERS = {"development": "o", "replication": "s"}
SHORT = {"development": "dev.", "replication": "repl."}


def finish(fig, folder, stem):
    for extension in ("png", "pdf", "svg"):
        metadata = {"Creator": "RagHarnessDebugger"} if extension == "pdf" else None
        fig.savefig(folder / f"{stem}.{extension}", bbox_inches="tight", dpi=220, metadata=metadata)
    plt.close(fig)


def draw_fig3(tables, folder):
    """Where each initial error ended, as a share of initial errors.

    The bracket marks errors with a valid correct candidate, the available repairs.
    The right column gives the share and count of available repairs that were missed.
    """
    outcomes = tables["initial_error_outcomes"].set_index("cohort")
    fig, ax = plt.subplots(figsize=(9, 1.7 + 0.95 * len(outcomes)), layout="constrained")
    labels = []
    for i, cohort in enumerate(outcomes.index):
        counts = {category: float(outcomes.loc[cohort, category]) for category in ORDER}
        errors = sum(counts.values())
        missed = errors - counts["no valid correct candidate"] - counts["repaired"]
        available = missed + counts["repaired"]
        labels.append(f"{str(cohort).capitalize()}\n{int(errors)} errors")
        left = 0.0
        for category, color in zip(ORDER, OUTCOME_COLORS):
            share = 100 * counts[category] / errors if errors else 0
            if not share:
                continue
            ax.barh(i, share, left=left, height=0.5, color=color, edgecolor="white")
            wide = share >= 6
            ax.text(
                left + share / 2,
                i if wide else i + 0.38,
                f"{share:.1f}",
                ha="center",
                va="center",
                fontsize=9,
                color="white" if wide and color != GREY else "#222",
            )
            left += share
        ax.text(
            103,
            i,
            f"{100 * missed / available:.0f}%\n{int(missed)}/{int(available)}"
            if available
            else "n/a",
            ha="left",
            va="center",
            fontsize=9,
        )
        if i == 0 and available:
            start = 100 * counts["no valid correct candidate"] / errors
            ax.plot(
                [start, start, 100, 100],
                [i - 0.31, i - 0.38, i - 0.38, i - 0.31],
                color="#444",
                lw=0.9,
                clip_on=False,
            )
            ax.text((start + 100) / 2, i - 0.47, "available repairs", ha="center", fontsize=9)
    ax.text(103, -0.62, "Missed", ha="left", va="center", fontsize=9, fontweight="bold")
    ax.set(
        xlim=(0, 100),
        ylim=(len(outcomes) - 0.4, -0.75),
        yticks=range(len(outcomes)),
        yticklabels=labels,
        xlabel="Share of initial errors",
    )
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.legend(
        handles=[
            Patch(color=color, label=OUTCOME_LEGEND[category])
            for category, color in zip(ORDER, OUTCOME_COLORS)
            if outcomes[category].sum()
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.32),
        ncol=3,
        fontsize=8,
        frameon=False,
    )
    finish(fig, folder, "fig3_initial_error_outcomes")


def draw_fig4(tables, folder):
    """Label-free flags scored against missed repairs.

    Filled markers are the flags with their bootstrap intervals. Hollow markers are the
    reading gate's selection cut to the blocked-conclusion flag's review budget, as point
    estimates. The dashed line is the expected recall of uniform random review.
    """
    flags = tables["flags_vs_missed_repairs"]
    same_budget = tables["flags_same_review_budget"]
    fig, ax = plt.subplots(figsize=(9, 5.2), layout="constrained")
    blocked, reading_gate = {}, []
    for row in flags.itertuples():
        if not np.isfinite(row.missed_repair_recall):
            continue
        low, high = json.loads(row.recall_ci95)
        x, y = 100 * row.review_fraction, 100 * row.missed_repair_recall
        ax.errorbar(
            x,
            y,
            yerr=[[max(0, y - 100 * low)], [max(0, 100 * high - y)]]
            if low is not None and high is not None
            else None,
            fmt=MARKERS.get(row.cohort, "o"),
            color=SIG[row.signal][1],
            markersize=7,
            capsize=3,
        )
        counts = f"{int(row.missed_repairs_found)}/{int(row.missed_repairs_total)}"
        if row.signal == "audit:blocked_conclusion":
            blocked[row.cohort] = (x, y)
            ax.annotate(
                f"{counts} at {x:.0f}% ({SHORT.get(row.cohort, row.cohort)})",
                (x, y),
                xytext=(11, 3) if row.cohort == "development" else (-11, 9),
                textcoords="offset points",
                ha="left" if row.cohort == "development" else "right",
                fontsize=8,
                color=SIG[row.signal][1],
            )
        elif row.signal == "gate_open":
            reading_gate.append((x, y, counts))
    gate_color = SIG["gate_open"][1]
    if reading_gate:
        ax.annotate(
            "Reading gate: " + ", ".join(counts for _, _, counts in reading_gate),
            (sum(x for x, _, _ in reading_gate) / len(reading_gate), reading_gate[0][1]),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
            fontsize=8,
            color=gate_color,
        )
    for row in same_budget[same_budget.signal == "gate_open"].itertuples():
        if not np.isfinite(row.missed_repair_recall):
            continue
        x, y = 100 * row.review_fraction, 100 * row.missed_repair_recall
        if row.cohort in blocked:
            ax.plot([x, blocked[row.cohort][0]], [y, blocked[row.cohort][1]], ":", color=gate_color)
        ax.plot(
            x,
            y,
            MARKERS.get(row.cohort, "o"),
            markerfacecolor="white",
            markeredgecolor=gate_color,
            markersize=7,
            zorder=3,
        )
        ax.annotate(
            f"{int(row.missed_repairs_found)}/{int(row.missed_repairs_total)}",
            (x, y),
            xytext=(9, -3) if row.cohort == "development" else (-9, -3),
            textcoords="offset points",
            ha="left" if row.cohort == "development" else "right",
            fontsize=8,
            color=gate_color,
        )
    xmax = max(30, flags.review_fraction.max() * 100 + 4) if len(flags) else 30
    ax.plot([0, xmax], [0, xmax], "--", color="#888", lw=0.9)
    ax.set(
        xlim=(0, xmax),
        ylim=(0, 108),
        xlabel="Executions flagged for review",
        ylabel="Missed repairs captured",
    )
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    handles = [Patch(color=color, label=label) for label, color in SIG.values()]
    handles += [
        plt.Line2D([], [], marker=marker, color="#555", ls="", label=cohort.capitalize())
        for cohort, marker in MARKERS.items()
    ]
    handles.append(
        plt.Line2D(
            [],
            [],
            marker="o",
            ls="",
            markerfacecolor="white",
            markeredgecolor=gate_color,
            label="Reading gate, same budget",
        )
    )
    handles.append(plt.Line2D([], [], ls="--", color="#888", label="Uniform random review"))
    ax.legend(
        handles=handles, loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8, frameon=False
    )
    finish(fig, folder, "fig4_flags_vs_missed_repairs")


def draw_figures(tables, folder):
    """Render Fig. 3 and Fig. 4 from the verified tables."""
    required = {"initial_error_outcomes", "flags_vs_missed_repairs", "flags_same_review_budget"}
    missing = sorted(required - set(tables))
    if missing:
        raise IntegrityError(f"Figure inputs are missing tables: {', '.join(missing)}")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    with plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    ):
        draw_fig3(tables, folder)
        draw_fig4(tables, folder)
