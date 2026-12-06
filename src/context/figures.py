"""Generate the five Experiment B figures from the exported evaluation data."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd


COLORS = {"N1": "#547695", "F1": "#a86b33", "N2": "#124d78", "F2": "#b04422", "F2-Crisp": "#656486"}
PREFERENCES = {"time_first": "Time-first", "balanced": "Balanced", "reliability_first": "Reliability-first"}


def save(directory, name, fig):
    fig.savefig(directory / f"{name}.png", dpi=170, facecolor="white")
    plt.close(fig)


def requirement_satisfaction(directory, main):
    preferences = main.preference.unique()
    fig, axes = plt.subplots(1, len(preferences), figsize=(10.6, 3.4), sharey=True, layout="constrained")
    scenarios = main.scenario.unique()
    x = np.arange(len(scenarios))
    for ax, preference in zip(np.atleast_1d(axes), preferences):
        panel = main[main.preference.eq(preference)]
        for offset, model in enumerate(("N1", "F1", "N2", "F2")):
            rows = panel.loc[panel.model.eq(model)].set_index("scenario").reindex(scenarios)
            height = rows.personal_requirement_satisfaction
            bars = ax.bar(x + (offset - 1.5) * .20, height, width=.18, color=COLORS[model], label=model)
            ax.bar_label(bars, labels=[f"{value:.1%}" if value < 1 else "" for value in height],
                         padding=2, fontsize=6, rotation=90)
        ax.set(xticks=x, xticklabels=scenarios, ylim=(0, 1.07), title=PREFERENCES[preference], axisbelow=True)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y", alpha=.15)
    np.atleast_1d(axes)[0].set_ylabel("Requests meeting the minimum buffer")
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncols=4, loc="outside lower center", fontsize=8)
    fig.suptitle("Personal requirement satisfaction")
    save(directory, "requirement_satisfaction", fig)


def tradeoff(directory, sensitivity, matches):
    sweep = sensitivity[sensitivity.sweep.isin(["eta", "alpha"])]
    scenarios = sweep.scenario.unique()
    n_cols = min(2, len(scenarios))
    n_rows = (len(scenarios) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(8.6, 3 * n_rows + .4), layout="constrained",
                             squeeze=False, sharex=True, sharey=True)
    normalizer = Normalize(0, 1)
    for ax, scenario in zip(axes.flat, scenarios):
        rows = sweep[sweep.scenario.eq(scenario)]
        for model, marker, size in (("N2", "s", 82), ("F2", "o", 33)):
            points = rows[rows.model.eq(model)].drop_duplicates(
                ["mean_extra_time_vs_b0_minutes", "mean_predicted_risk", "mean_comfort"])
            scatter = ax.scatter(points.mean_extra_time_vs_b0_minutes, points.mean_predicted_risk * 100,
                                 c=points.mean_comfort, cmap="viridis", norm=normalizer, marker=marker,
                                 s=size, edgecolor="#263342", linewidth=.6)
        match = next((item for item in matches if item["scenario"] == scenario and item["reference_model"] == "F2"
                      and item["matched_on"] == "mean_extra_time_vs_b0_minutes"), None)
        if match is not None and all(match[m]["mean_predicted_risk"] is not None for m in ("N2", "F2")):
            points = [match[model] for model in ("N2", "F2")]
            ax.plot([p["mean_extra_time_vs_b0_minutes"] for p in points],
                    [100 * p["mean_predicted_risk"] for p in points], color="#222", ls="--", lw=1, zorder=0)
            ax.scatter([p["mean_extra_time_vs_b0_minutes"] for p in points],
                       [100 * p["mean_predicted_risk"] for p in points], facecolors="none",
                       edgecolors="#222", marker="o", s=155, linewidth=1.0)
        ax.set(title=scenario)
        ax.grid(alpha=.17)
    for ax in list(axes.flat)[len(scenarios):]:
        ax.set_visible(False)
    legend = [Line2D([], [], marker=marker, ls="none", markerfacecolor="white", color="#263342", label=model)
              for model, marker in (("N2", "s"), ("F2", "o"))]
    legend.append(Line2D([], [], marker="o", markerfacecolor="white", ls="--", color="#263342",
                         label="Nearest-time pair to default F2"))
    axes.flat[0].legend(handles=legend, frameon=False, loc="upper right", fontsize=8)
    fig.supxlabel("Mean added time vs B0 (min)", fontsize=9)
    fig.supylabel("Mean M2b risk (%)", fontsize=9)
    fig.colorbar(scatter, ax=axes, shrink=.81, label="Mean comfort membership")
    fig.suptitle("Time, risk and comfort across weight sweeps · Balanced")
    save(directory, "time_risk_comfort_tradeoff", fig)


def buffer_sensitivity(directory, sensitivity):
    sweep = sensitivity[sensitivity.sweep.eq("minimum_buffer")]
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.5), layout="constrained")
    shared = sweep[sweep.model.eq("N2")]
    axes[0].plot(shared.value, shared.recommendation_coverage, marker="o", color="#124d78")
    axes[0].set(ylabel="Requests with a recommendation", ylim=(0, 1.04))
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    for model, rows in sweep.groupby("model", sort=False):
        if model != "F2-Crisp":
            axes[1].plot(rows.value, rows.mean_extra_time_vs_b0_minutes, marker="o", color=COLORS[model], label=model,
                         ls="--" if model == "F2" else "-")
    axes[1].set_ylabel("Mean added time vs B0 (min)")
    axes[1].legend(frameon=False)
    for ax in axes:
        ax.set(xlabel="Minimum personal buffer h (min)", xticks=shared.value)
        ax.grid(alpha=.2)
    fig.suptitle("Minimum buffer sensitivity · Balanced")
    save(directory, "buffer_sensitivity", fig)


def context_responsiveness(directory, summary, preference):
    response = pd.DataFrame(summary["responsiveness"])
    response = response[response.preference.eq(preference)]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6), layout="constrained")
    for ax, model in zip(axes, ("N2", "F2")):
        matrix = response[response.model.eq(model)].pivot(
            index="from_scenario", columns="to_scenario", values="route_switch_rate_when_both_recommended")
        image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
        ax.set(title=model, xlabel="To scenario", ylabel="From scenario",
               xticks=range(len(matrix.columns)), xticklabels=matrix.columns,
               yticks=range(len(matrix.index)), yticklabels=matrix.index)
        for (i, j), value in np.ndenumerate(matrix.to_numpy()):
            ax.text(j, i, f"{value:.1%}" if np.isfinite(value) else "—", ha="center", va="center",
                    color="white" if value >= .57 else "#14283b", fontsize=9)
    fig.colorbar(image, ax=axes, shrink=.78, format=PercentFormatter(1), label="Switched route")
    fig.suptitle(f"Route switches among requests recommended in both scenarios · {PREFERENCES[preference]}")
    save(directory, "context_responsiveness", fig)


def fuzzy_crisp_comfort(directory, sensitivity, case):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    controlled = pd.DataFrame(case["controlled_comfort_boundary"])
    nearby = sensitivity[sensitivity.sweep.eq("comfort_boundary")].dropna(subset=["vs_previous_n_route_switches"])
    target = (nearby.value.iloc[0] + sensitivity.loc[sensitivity.sweep.eq("comfort_boundary"), "value"].min()) / 2
    for model, rows in controlled.groupby("model", sort=False):
        kwargs = {"drawstyle": "steps-post"} if model == "F2-Crisp" else {}
        axes[0].plot(rows.a_slack_minutes, rows.a_score, color=COLORS[model], label=model, **kwargs)
    axes[0].axhline(controlled.b_score.iloc[0], color="#333", ls=":", label="B score")
    axes[0].axvline(target, color="#777", ls="--", lw=.8)
    axes[0].set(title="Controlled A/B replay · Time-first", xlabel="Varied scheduled slack for Route A (min)",
                ylabel="Suitability score (0–100)")
    axes[0].legend(frameon=False, fontsize=8)
    target_sweep = sensitivity[sensitivity.sweep.eq("comfort_target")]
    for model in ("F2", "F2-Crisp"):
        rows = target_sweep[target_sweep.model.eq(model)].dropna(subset=["vs_previous_n_route_switches"])
        axes[1].plot(rows.value, rows.vs_previous_route_switch_rate_when_both_recommended, marker="o",
                     color=COLORS[model], label=model, ls="--" if model == "F2-Crisp" else "-")
    switches = nearby.set_index("model").vs_previous_n_route_switches
    epsilon = nearby.value.iloc[0] - target
    axes[1].set(title="Replay · Balanced", xlabel="Comfort target c (min)", ylabel="Switches from previous sampled target")
    axes[1].set_xticks(target_sweep.value.unique())
    axes[1].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1].grid(alpha=.18)
    axes[1].legend(frameon=False, fontsize=8)
    fig.suptitle(f"Continuous vs crisp comfort  ·  c = {target:g} ± {epsilon:g} min: "
                 f"{switches['F2']:.0f} F2 switches, {switches['F2-Crisp']:.0f} Crisp switches", fontsize=11)
    save(directory, "fuzzy_crisp_comfort", fig)


def render(directory, comparison, sensitivity, summary, case):
    directory.mkdir()
    preference = sensitivity.preference.iloc[0]
    with plt.rc_context({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "semibold", "text.color": "#24364a", "axes.labelcolor": "#24364a"}):
        requirement_satisfaction(directory, comparison)
        tradeoff(directory, sensitivity, summary["matched_tradeoffs"])
        buffer_sensitivity(directory, sensitivity)
        context_responsiveness(directory, summary, preference)
        fuzzy_crisp_comfort(directory, sensitivity, case)
