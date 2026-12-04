"""Publication figures for the frozen model and its replay."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .inference import PREFERENCE_TERMS, RISK_TERMS, TIME_TERMS, partition


def render(directory, model, profiles, sweep, numeric, comparison):
    with plt.rc_context({"figure.dpi": 160, "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.labelcolor": "#273447",
                         "text.color": "#273447", "axes.titleweight": "semibold"}):
        _memberships(directory, model)
        _matrices(directory, model)
        _surfaces(directory, model, profiles)
        _preference(directory, sweep)
        _comparison(directory, sweep, numeric, comparison, profiles)


def _save(directory, name, fig):
    fig.savefig(directory / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _memberships(directory, model):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.1), sharey=True, layout="constrained")
    series = ((model.additional_time_minutes, 22, TIME_TERMS, "Additional travel time (min)"),
              (model.risk_percent, 8, RISK_TERMS, "Predicted timing risk (%)"),
              (model.reliability_preference, 1, PREFERENCE_TERMS, "Reliability preference, u"))
    for ax, (knots, limit, terms, label) in zip(axes, series):
        x = np.unique(np.r_[np.linspace(0, limit, 240), knots])
        for y, term, color, style in zip(partition(x, knots).T, terms, ("#18659a", "#9d5519", "#655394"), ("-", "--", "-.")):
            ax.plot(x, y, label=term, color=color, ls=style, lw=2)
        ax.set(xlabel=label, xlim=(0, limit), ylim=(-0.02, 1.04), xticks=sorted({limit, *knots}))
        ax.legend(loc="upper center", ncols=3, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.13), handlelength=1.2)
        ax.grid(axis="y", alpha=0.18)
    axes[0].set_ylabel("Membership degree")
    _save(directory, "membership_functions.png", fig)


def _matrices(directory, model):
    fig, axes = plt.subplots(1, 3, figsize=(9.7, 3), sharex=True, sharey=True, layout="constrained")
    for ax, matrix, label in zip(axes, model.rules, PREFERENCE_TERMS):
        image = ax.imshow(matrix, cmap="viridis", vmin=0, vmax=100)
        for (row, col), score in np.ndenumerate(matrix):
            ax.text(col, row, f"{score:g}", ha="center", va="center", color="white" if score < 55 else "#151524")
        ax.set(xticks=np.arange(3), xticklabels=RISK_TERMS, yticks=np.arange(3), yticklabels=TIME_TERMS,
               xlabel="Timing risk", title=label)
        ax.tick_params(length=0)
    axes[0].set_ylabel("Additional travel time")
    fig.colorbar(image, ax=axes, shrink=0.79, label="Singleton score")
    _save(directory, "rule_matrices.png", fig)


def _surfaces(directory, model, profiles):
    x = np.linspace(0, 22, 133)
    y = np.linspace(0, 8, 161)
    t, p = np.meshgrid(x, y)
    memberships = model.memberships(t, p / 100)
    fig, axes = plt.subplots(1, 3, figsize=(11.1, 3.5), sharex=True, sharey=True, layout="constrained")
    for ax, value, term in zip(axes, profiles.values(), PREFERENCE_TERMS):
        scores = model.scores(*memberships, value)
        image = ax.contourf(x, y, scores, levels=np.arange(0, 101, 5), cmap="viridis", vmin=0, vmax=100)
        ax.contour(x, y, scores, levels=(20, 40, 60, 80), colors="white", linewidths=0.6, alpha=0.64)
        ax.set(xlabel="Additional travel time (min)", title=f"{term}  ·  u={value:g}")
    axes[0].set_ylabel("Predicted timing risk (%)")
    fig.colorbar(image, ax=axes, shrink=0.9, ticks=np.arange(0, 101, 20), label="Suitability")
    _save(directory, "suitability_surfaces.png", fig)


def _preference(directory, sweep):
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.35), sharex=True, layout="constrained")
    fields = (("mean_extra_time_vs_b0_minutes", "Mean extra time (min)", 1),
              ("mean_predicted_risk", "Mean predicted timing risk (%)", 100),
              ("n_changed_from_previous", "Requests changing route", 1))
    for ax, (column, label, factor) in zip(axes, fields):
        for name, color, style in (("F1", "#176a8b", "-"), ("F0", "#9d5519", "--")):
            data = sweep.loc[sweep.model.eq(name)]
            x, y = data.reliability_preference, data[column] * factor
            switches = column.startswith("n_")
            ax.plot(x, y, label=name, color=color, linestyle=style, marker="o" if switches else None,
                    drawstyle="default" if switches else "steps-post", lw=1.7, ms=2.3)
        ax.set(xlabel="Reliability preference, u", ylabel=label, xlim=(-0.02, 1.02), xticks=[0, 0.25, 0.5, 0.75, 1])
        ax.grid(axis="y", alpha=0.18)
    axes[0].legend(frameon=False)
    _save(directory, "preference_sensitivity.png", fig)


def _comparison(directory, sweep, numeric, comparison, profiles):
    fig, ax = plt.subplots(figsize=(7.5, 4.8), layout="constrained")
    x, y = "mean_extra_time_vs_b0_minutes", "mean_predicted_risk"
    fuzzy = sweep.loc[sweep.model.eq("F1")]
    n1 = numeric[[x, y]].drop_duplicates()
    f1 = fuzzy[[x, y]].drop_duplicates()
    ax.scatter(n1[x], 100 * n1[y], marker="o", s=56, facecolor="none", edgecolor="#6b5b98", lw=1.5,
               label=f"N1 · {len(n1)} outcomes from {len(numeric)} λ values")
    ax.scatter(f1[x], 100 * f1[y], marker="^", s=27, color="#176a8b",
               label=f"F1 · {len(f1)} outcomes from {len(fuzzy)} u values")
    for name, marker in zip(profiles, ("s", "D", "P")):
        pair = comparison.loc[comparison.policy.isin(["N1_" + name, "F1_" + name])]
        pair = pair[[x, y]].round(12).drop_duplicates()
        ax.scatter(pair[x], 100 * pair[y], marker=marker, facecolor="none", edgecolor="#273447", s=140, zorder=5,
                   label=name.replace("_", " ").capitalize())
    ax.set(xlabel="Mean additional travel time vs B0 (min)", ylabel="Mean predicted timing risk (%)",
           title="Numeric and Fuzzy replay trade-offs")
    ax.grid(alpha=0.18)
    ax.legend(frameon=False, loc="upper right")
    _save(directory, "numeric_fuzzy_comparison.png", fig)
