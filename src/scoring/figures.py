"""Visual checks for the route decision experiment."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


PROFILE_MARKS = {"time_first": "o", "balanced": "s", "reliability_first": "D"}
PROFILE_NAMES = {"time_first": "Time-first", "balanced": "Balanced", "reliability_first": "Reliability-first"}
A_COLOR, B_COLOR = "#265b9a", "#9b472d"


def save(fig, path):
    fig.savefig(path, dpi=175, facecolor="white")
    plt.close(fig)


def preference_sensitivity(case, sweep, path):
    fig, ax = plt.subplots(figsize=(8.8, 4.6), layout="constrained")
    for route, color in zip(case["routes"], [A_COLOR, B_COLOR]):
        letter = route["route_id"]
        ax.plot(sweep.preference_lambda, sweep[f"route_{letter}_cost"], lw=2.4, color=color,
                label=f'Route {letter} · {route["station"]}')
    switch = case["break_even_lambda"]
    if switch is not None:
        ax.axvline(switch, color="#667784", ls=":", lw=1.25)
        cost_at_switch = case["routes"][1]["travel_time_minutes"] + switch * sweep.route_B_risk_pp.iloc[0]
        ax.annotate(f"Break-even λ = {switch:.3f}", (switch, cost_at_switch),
                    xytext=(-12, 27), ha="right", textcoords="offset points", color="#526377",
                    arrowprops={"arrowstyle": "-", "color": "#667784", "lw": 1})
    for item in case["profiles"]:
        winner = item["recommendation"]
        ax.scatter(item["preference_lambda"], item["costs"][winner], color=A_COLOR if winner == "A" else B_COLOR,
                   marker=PROFILE_MARKS[item["profile"]], s=48, edgecolor="white", zorder=5)
    ax.set(xlabel="λ (minutes per risk percentage point)", ylabel="Generalized cost (equivalent minutes)",
           title="The route recommendation changes at the cost crossing")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False)
    save(fig, path)


def pareto_frontier(candidates, scores, request, path):
    fig, ax = plt.subplots(figsize=(8.1, 4.8), layout="constrained")
    pool = candidates[candidates.request_id.eq(request)]
    flags = scores[(scores.request_id.eq(request)) & scores.preference_profile.eq("balanced")]
    view = pool.merge(flags[["route_id", "pareto_dominated"]], on="route_id", validate="one_to_one")
    for flag, color, label, marker in [(True, "#8796a4", "Dominated", "o"), (False, "#087e78", "Pareto frontier", "D")]:
        points = view[view.pareto_dominated.eq(flag)]
        ax.scatter(points.travel_time_minutes, points.predicted_risk * 100, c=color, s=46, marker=marker, label=label)
    positive = view.predicted_risk.dropna().gt(0).all()
    if positive:
        ax.set_yscale("log")
    day = f'{view.service_date.iloc[0][:4]}-{view.service_date.iloc[0][4:6]}-{view.service_date.iloc[0][6:]}'
    ax.set(title=f'Real request · {day} {view.request_time.iloc[0]}', xlabel="Journey time including initial wait (min)",
           ylabel="Predicted timing-shortfall risk (% · log scale)" if positive else "Predicted timing-shortfall risk (%)")
    ax.grid(alpha=0.19)
    ax.legend(frameon=False)
    save(fig, path)


def time_risk_tradeoff(sweep, comparison, profiles, path):
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.15), layout="constrained")
    for ax, col, unit in (
        (axes[0], "mean_extra_time_vs_b0_minutes", "Additional time vs B0 (min)"),
        (axes[1], "mean_predicted_risk_reduction_vs_b0_pp", "Predicted risk reduction vs B0 (pp)"),
    ):
        ax.step(sweep.preference_lambda, sweep[col], where="post", color=A_COLOR, lw=2.1, label="N1")
        for profile, weight in profiles.items():
            row = sweep.loc[np.isclose(sweep.preference_lambda, weight)].iloc[0]
            ax.scatter(weight, row[col], s=38, color=A_COLOR, marker=PROFILE_MARKS[profile], zorder=3,
                       label=PROFILE_NAMES[profile])
        baseline = comparison.loc[comparison.policy.eq("B1"), col].iloc[0]
        ax.axhline(baseline, color=B_COLOR, lw=1.25, ls="--", label="B1 · Maximum slack")
        ax.axhline(0, color="#8796a4", lw=1, ls=":", label="B0 · Fastest")
        ax.set(xlabel="λ (minutes per risk percentage point)", ylabel=unit)
        ax.grid(alpha=0.16)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False, fontsize=8)
    fig.suptitle("Travel-time and risk trade-off across the common test requests")
    save(fig, path)
