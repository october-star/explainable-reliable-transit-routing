"""Export the training-delay and held-out probability plots."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from .models import score_queries


COLORS = {"M0": "#64748b", "M1": "#2563eb", "M2a": "#7c3aed", "M2b": "#a85520",
          "M3a": "#0d9488", "M3b": "#be185d"}
STATIONS = {"Bern": "#245bab", "Olten": "#b45332"}


def save(fig, output):
    fig.savefig(output, dpi=175, facecolor="white")
    plt.close(fig)


def net_delay_distribution(train, output):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.1), layout="constrained")
    values = train.net_transfer_delay_seconds.to_numpy(dtype=float) / 60
    lo, hi = np.quantile(values, [0.01, 0.99])
    bins = np.linspace(lo, hi, 31)
    for station, color in STATIONS.items():
        delay = np.sort(train.loc[train.station.eq(station), "net_transfer_delay_seconds"].to_numpy(dtype=float) / 60)
        axes[0].hist(delay, bins=bins, weights=np.full(len(delay), 1 / len(delay)),
                     histtype="step", lw=2.2, color=color, label=f"{station} (n={len(delay):,})")
        axes[1].step(delay, np.arange(1, len(delay) + 1) / len(delay), where="post", lw=2.2, color=color)
    axes[0].set(title="Training distribution · pooled 1st–99th percentiles shown",
                xlabel="Net transfer delay (min)", ylabel="Share of all station observations")
    axes[0].legend(frameon=False)
    axes[1].set(title="Empirical CDF · full training range", xlabel="Net transfer delay (min)", ylabel="Cumulative share")
    for axis in axes:
        axis.axvline(0, color="#9aa5b1", lw=1, ls=":")
        axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        axis.grid(axis="y", alpha=0.18)
    save(fig, output)


def risk_curves(retained, support, chosen, output):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5), sharex=True, sharey=True, layout="constrained")
    for axis, (station, (lo, hi)) in zip(axes, support.items()):
        slack = np.arange(lo, hi + 1)
        queries = pd.DataFrame({"station": station, "planned_slack_seconds": slack})
        for model, item in retained.items():
            values = score_queries(item["model"], support, queries)[0]
            axis.plot(slack / 60, values, color=COLORS[model], linewidth=2.6 if model == chosen else 1.45,
                      linestyle="--" if model in ("M0", "M2a", "M3a") else "-",
                      drawstyle="steps-post" if model in ("M1", "M3a", "M3b") else "default",
                      label=f"{model} · selected" if model == chosen else model)
        axis.set(title=station, xlabel="Scheduled transfer slack (min)")
        axis.grid(alpha=0.18)
    axes[0].set_ylabel("Predicted timing-shortfall probability")
    axes[0].yaxis.set_major_formatter(PercentFormatter(xmax=1))
    axes[1].legend(frameon=False, ncols=2)
    save(fig, output)


def calibration_plot(calibration, model_order, chosen, output):
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.2), sharex=True, sharey=True, layout="constrained")
    visible = calibration[calibration.n.gt(0)]
    extent = max(0.04, float(visible[["observed_risk", "mean_predicted_risk"]].max().max()) * 1.15)
    for axis, model in zip(axes.flat, model_order):
        data = visible[visible.model.eq(model)]
        axis.plot([0, extent], [0, extent], ls=":", lw=1.2, color="#64748b")
        axis.plot(data.mean_predicted_risk, data.observed_risk, ".-", lw=1.1, ms=8, color=COLORS[model])
        for i, row in enumerate(data.itertuples(index=False)):
            near_right = row.mean_predicted_risk > 0.8 * extent
            x_offset = -5 if near_right else 5
            y_offset = 7 + 10 * (i % 2) if row.observed_risk < 0.012 else 7
            axis.annotate(f"n={row.n:,}", (row.mean_predicted_risk, row.observed_risk),
                          xytext=(x_offset, y_offset), textcoords="offset points",
                          ha="right" if near_right else "left", fontsize=8)
        axis.set(title=f"{model} · selected" if model == chosen else model,
                 xlim=(-extent * 0.04, extent), ylim=(-extent * 0.04, extent))
        axis.grid(alpha=0.16)
    axes.flat[0].xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    axes.flat[0].yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    fig.supxlabel("Mean predicted timing-shortfall probability")
    fig.supylabel("Observed timing-shortfall frequency")
    save(fig, output)


def model_comparison(comparison, output):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True, layout="constrained")
    y = np.arange(len(comparison))
    selected = comparison.model + comparison.selected.astype(bool).map({True: " · selected", False: ""})
    for axis, field, low, high, label in (
        (axes[0], "brier_score", "brier_ci_low", "brier_ci_high", "Test Brier Score (lower is better)"),
        (axes[1], "brier_skill_score", "bss_ci_low", "bss_ci_high", "Test Brier Skill Score (higher is better)"),
    ):
        for i, row in enumerate(comparison.to_dict("records")):
            color = COLORS[row["model"]]
            axis.hlines(i, row[low], row[high], color=color, alpha=0.65, lw=2)
            axis.scatter(row[field], i, color=color, s=35 if row["selected"] else 23, zorder=3)
        axis.set_xlabel(label)
        axis.grid(axis="x", alpha=0.18)
    axes[0].set_yticks(y, labels=selected)
    axes[0].invert_yaxis()
    axes[1].axvline(0, color="#64748b", lw=1, ls=":")
    fig.suptitle("Common test set · 95% operating-day bootstrap intervals")
    save(fig, output)
