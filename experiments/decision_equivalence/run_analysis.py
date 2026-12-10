"""Run the freeze-preserving Q8 score and preference-boundary analysis."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from src.scoring.fuzzy.inference import Sugeno
from .preference_sweep import margin_metrics, sweep_preferences
from .score_decomposition import decompose, score_pairs, survey_pool


ROOT = Path(__file__).resolve().parents[2]
FUZZY_COLOR = "#216B92"
CRISP_COLOR = "#B65B2D"
NEAR_TIE_POINTS = 1.0
SWEEP_POINTS = 201


def save_figure(fig, destination):
    fig.savefig(destination, dpi=180, facecolor="white")
    plt.close(fig)


def preference_axis(ax, ticks):
    ax.set_xticks(ticks, labels=[f"{u:.2f}" for u in ticks])
    ax.set_xlabel("Reliability preference (u)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#DDE5EB", linewidth=0.7)
    ax.set_axisbelow(True)


def make_figures(survey, sweep, switches, model, pool, destination):
    destination.mkdir()
    ticks = survey.preference_u.to_numpy()
    colors = {"fuzzy": FUZZY_COLOR, "crisp": CRISP_COLOR}
    labels = {"fuzzy": "Fuzzy V1", "crisp": "Crisp F0"}

    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(9, 4), layout="constrained")
    for ax, route in zip(axes, ("a", "b")):
        for name in colors:
            ax.scatter(ticks, survey[f"{name}_score_{route}"], color=colors[name], s=48, label=labels[name])
        preference_axis(ax, ticks)
        ax.set_ylim(0, 105)
        ax.set_title(f"Route {route.upper()}")
    axes[0].set_ylabel("Route suitability score (0–100)")
    axes[1].legend(frameon=False, loc="lower right")
    fig.suptitle("Q8 suitability scores by preference", x=0.01, ha="left", fontweight="bold")
    save_figure(fig, destination / "score_comparison.png")

    fig, ax = plt.subplots(figsize=(8, 4.4), layout="constrained")
    width = 0.077
    for offset, name in zip((-width / 2, width / 2), colors):
        ax.bar(ticks + offset, survey[f"{name}_margin"], width=width, color=colors[name], label=labels[name])
    ax.axhline(0, color="#20394F", linewidth=1)
    preference_axis(ax, ticks)
    ax.set_ylabel("Suitability margin, B − A (points)")
    ax.set_title("Score margins at the five survey preferences", loc="left", fontweight="bold")
    ax.legend(frameon=False, loc="upper left")
    save_figure(fig, destination / "score_margin.png")

    fig, ax = plt.subplots(figsize=(8.5, 4.6), layout="constrained")
    breakpoints = sorted({0.0, 1.0} | {point["switch_u_estimate"] for family in switches.values()
                                      for point in family})
    decision_segments = list(zip(breakpoints, breakpoints[1:]))
    choices = score_pairs(model, pool, [(left + right) / 2 for left, right in decision_segments])
    bands = [(left, right) for (left, right), agrees in zip(decision_segments, choices.decision_agreement)
             if not agrees]
    for i, (left, right) in enumerate(bands):
        ax.axvspan(left, right, color="#E3D7EA", alpha=0.65, label="Different recommendations" if i == 0 else None)
    ax.plot(sweep.preference_u, sweep.fuzzy_margin, color=FUZZY_COLOR, linewidth=2.1, label=labels["fuzzy"])
    anchors = model.reliability_preference
    edges = [0.0, *((a + b) / 2 for a, b in zip(anchors, anchors[1:])), 1.0]
    crisp_levels = score_pairs(model, pool, [(a + b) / 2 for a, b in zip(edges, edges[1:])]).crisp_margin
    ax.stairs(crisp_levels, edges, baseline=None, color=CRISP_COLOR, linewidth=2, label=labels["crisp"])
    for name in colors:
        ax.scatter(ticks, survey[f"{name}_margin"], facecolor="white", edgecolor=colors[name],
                   linewidth=1.4, s=41, zorder=5, label="Survey preference levels" if name == "fuzzy" else None)
        for point in switches[name]:
            ax.axvline(point["switch_u_estimate"], linestyle=":", color=colors[name], linewidth=1.1)
    ax.axhline(0, color="#20394F", linewidth=1)
    preference_axis(ax, ticks)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylabel("Suitability margin, B − A (points)")
    ax.set_title("Crisp switches to B at a lower preference than Fuzzy", loc="left", fontweight="bold")
    ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=9)
    save_figure(fig, destination / "preference_boundary.png")


def run(inputs_path, config_path, output):
    inputs = json.loads(inputs_path.read_text(encoding="utf-8"))
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    model = Sugeno.from_config(config)
    pool = survey_pool(inputs["question"], inputs["routes"], config["score_tolerance"])
    profiles = pd.DataFrame(inputs["survey_profiles"])
    survey = score_pairs(model, pool, profiles.preference_u)
    comparison, rules = decompose(model, pool, survey)
    survey = profiles.merge(survey, on="preference_u", validate="one_to_one")
    survey["explicit_choices"] = survey.human_a + survey.human_b
    survey["fuzzy_near_tie"] = survey.fuzzy_margin.abs() <= NEAR_TIE_POINTS + 1e-12
    survey["crisp_near_tie"] = survey.crisp_margin.abs() <= NEAR_TIE_POINTS + 1e-12
    weights = survey.explicit_choices.to_numpy()
    cohort = inputs["survey_cohort"]
    expected_explicit = cohort["explicit_a_or_b_choices"] - cohort["explicit_choices_with_unmapped_preference"]
    if weights.sum() != expected_explicit:
        raise ValueError("The aggregate preference counts do not match the eligible survey cohort")

    sweep, switches = sweep_preferences(model, pool, SWEEP_POINTS)
    sweep["fuzzy_near_tie"] = sweep.fuzzy_margin.abs() <= NEAR_TIE_POINTS + 1e-12
    sweep["crisp_near_tie"] = sweep.crisp_margin.abs() <= NEAR_TIE_POINTS + 1e-12
    divergence = sweep.loc[~sweep.decision_agreement]
    summary = {
        "input_file": inputs_path.name,
        "input_sha256": sha256(inputs_path.read_bytes()).hexdigest(),
        "frozen_config": config_path.name,
        "frozen_config_sha256": sha256(config_path.read_bytes()).hexdigest(),
        "route_score_comparisons": len(comparison),
        "rule_activations": {name: int(count) for name, count in rules.model.value_counts().items()},
        "ranking_tie_tolerance": config["score_tolerance"],
        "near_tie_threshold_points": NEAR_TIE_POINTS,
        "survey_unique_inputs": margin_metrics(survey, NEAR_TIE_POINTS),
        "survey_choice_weighted": margin_metrics(survey, NEAR_TIE_POINTS, weights),
        "survey_cohort": cohort,
        "human_choice_matches": {
            name: int(np.where(survey[f"{name}_choice"] == "A", survey.human_a, survey.human_b).sum())
            for name in ("fuzzy", "crisp")
        },
        "preference_sweep": {
            "u_step": 1 / (SWEEP_POINTS - 1),
            **margin_metrics(sweep, NEAR_TIE_POINTS),
            "switch_points": switches,
            "divergent_grid_min_u": None if divergence.empty else float(divergence.preference_u.min()),
            "divergent_grid_max_u": None if divergence.empty else float(divergence.preference_u.max()),
        },
    }
    output.mkdir(parents=True, exist_ok=False)
    for name, table in (("score_comparison", comparison), ("rule_contributions", rules), ("score_margins", survey),
                        ("preference_sweep", sweep), ("decision_divergence", divergence)):
        table.to_csv(output / f"{name}.csv", index=False, float_format="%.12g")
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    make_figures(survey, sweep, switches, model, pool, output / "figures")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=Path(__file__).with_name("survey_q8.json"))
    parser.add_argument("--config", type=Path, default=ROOT / "configs/fuzzy_model_v1.yaml")
    parser.add_argument("--output", type=Path, default=ROOT / "results/decision_equivalence")
    args = parser.parse_args()
    summary = run(args.inputs, args.config, args.output)
    sweep = summary["preference_sweep"]
    print(f"Survey comparisons: {summary['survey_unique_inputs']['comparisons']}")
    print(f"Preference sweep: {sweep['decision_divergence_count']}/{sweep['comparisons']} different recommendations")


if __name__ == "__main__":
    main()
