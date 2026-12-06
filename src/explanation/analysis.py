"""Analyze complete participant blocks and render descriptive study figures."""

import csv
import re
from math import isfinite
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd

from .questions import LIKERT, OBJECTIVES
from .stimuli import CONDITIONS

COLUMNS = ("participant_id", "version", "position", "case_id", "condition", "response_time_seconds",
           *OBJECTIVES, "selected_route", "reason", *LIKERT)
OBJECTIVE_METRICS = ("comprehension", *OBJECTIVES)
METRICS = (*OBJECTIVE_METRICS, "response_time_seconds", *LIKERT, "recommendation_agreement",
           "constraint_satisfaction")
CONTEXT_CASES = ("C04", "C05", "C06")
CONDITION_LABELS = ("E0 Numeric", "E1 Natural language", "E2 Fuzzy")
COMPARISONS = (("E2", "E1"), ("E1", "E0"), ("E2", "E0"))

LABELS = {
    "comprehension": "Overall accuracy", "risk": "Risk comparison", "tradeoff": "Trade-off",
    "preference": "Preference fit", "uncertainty": "Uncertainty", "response_time_seconds": "Response time (s)",
    "clarity": "Clarity", "usefulness": "Usefulness", "preference_alignment": "Preference fit",
    "confidence": "Decision confidence", "autonomy": "Autonomy", "uncertainty_transparency": "Risk transparency",
    "recommendation_agreement": "Recommendation agreement", "constraint_satisfaction": "Hard constraints satisfied",
}


def read_responses(paths, cases, versions):
    by_id = {case["id"]: case for case in cases}
    records = []
    for path in paths:
        with Path(path).open(encoding="utf-8-sig", newline="") as handle:
            rows = csv.DictReader(handle)
            if tuple(rows.fieldnames or ()) != COLUMNS:
                raise ValueError(f"{path}: CSV columns do not match the questionnaire export")
            for line, row in enumerate(rows, 2):
                try:
                    records.append(score_response(row, by_id, versions))
                except (TypeError, ValueError, KeyError, IndexError) as exc:
                    raise ValueError(f"{path}:{line}: {exc}") from exc
    return records


def score_response(row, cases, versions):
    if None in row or any(value is None for value in row.values()):
        raise ValueError("CSV row has an unexpected number of fields")
    if not re.fullmatch(r"P[0-9]{3,6}", row["participant_id"]):
        raise ValueError("Invalid anonymous participant ID")
    version, position = row["version"], int(row["position"])
    if not 1 <= position <= 6:
        raise ValueError("Task position must be 1–6")
    assignment = versions[version][position - 1]
    if any(row[key] != value for key, value in assignment.items()):
        raise ValueError("Case or condition disagrees with assigned version and task position")
    case = cases[row["case_id"]]
    scores = {}
    for key in OBJECTIVES:
        question = case["questions"][key]
        if row[key] not in question["options"]:
            raise ValueError(f"Invalid response to {key}")
        scores[key] = int(row[key] == question["key"])
    seconds = float(row["response_time_seconds"])
    if not isfinite(seconds) or seconds <= 0:
        raise ValueError("Response time must be finite and positive")
    scores.update({key: int(row[key]) for key in LIKERT})
    if any(not 1 <= scores[key] <= 5 for key in LIKERT):
        raise ValueError("Ratings must be 1–5")
    routes = {route["route"]: route for route in case["routes"]}
    choice = row["selected_route"]
    if choice not in (*routes, "neither") or not row["reason"].strip() or len(row["reason"]) > 500:
        raise ValueError("A route choice and a short reason are required")
    scores["recommendation_agreement"] = int(choice == (case["recommendation"] or "neither"))
    scores["constraint_satisfaction"] = (
        (int(routes[choice]["eligible"]) if choice in routes else None)
        if case["id"] in CONTEXT_CASES else None
    )
    return {
        **{key: row[key] for key in ("participant_id", "version", "case_id", "condition", "selected_route")},
        "position": position, "comprehension": sum(scores[key] for key in OBJECTIVES) / len(OBJECTIVES),
        "response_time_seconds": seconds, **scores,
    }


def distribution(values):
    eligible = values.dropna().to_numpy(dtype=float)
    if not len(eligible):
        return dict(n=0, median=None, q1=None, q3=None)
    a, b, c = np.quantile(eligible, [.25, .5, .75])
    return dict(n=len(eligible), median=float(b), q1=float(a), q3=float(c))


def summarize(records):
    responses = pd.DataFrame(records, columns=[*COLUMNS, "comprehension", "recommendation_agreement",
                                               "constraint_satisfaction"])
    if responses.duplicated(["participant_id", "position"]).any():
        raise ValueError("Duplicate task position for a participant")
    groups = responses.groupby("participant_id")
    if groups.version.nunique().gt(1).any():
        raise ValueError("A participant submitted more than one version")
    complete_ids = groups.size().loc[lambda counts: counts.eq(6)].index
    complete = responses.loc[responses.participant_id.isin(complete_ids)]
    by_person = complete.groupby(["participant_id", "condition"])[list(METRICS)].mean()
    by_condition = {condition: {} for condition in CONDITIONS}
    differences = {f"{left}_minus_{right}": {} for left, right in COMPARISONS}
    for metric in METRICS:
        wide = by_person[metric].unstack("condition").reindex(columns=CONDITIONS)
        for condition in CONDITIONS:
            by_condition[condition][metric] = distribution(wide[condition])
        for left, right in COMPARISONS:
            differences[f"{left}_minus_{right}"][metric] = distribution(wide[left] - wide[right])

    return {
        "status": "no_responses" if responses.empty else
        ("complete_blocks_available" if len(complete_ids) else "incomplete_responses_only"),
        "response_rows_received": len(responses), "participants_received": len(groups),
        "complete_participants": len(complete_ids), "excluded_incomplete_participants": len(groups) - len(complete_ids),
        "versions_complete": {f"V{i}": int(complete.loc[complete.version.eq(f"V{i}"), "participant_id"].nunique())
                              for i in range(1, 7)},
        "choice_counts": {
            condition: {route: int((complete.condition.eq(condition) & complete.selected_route.eq(route)).sum())
                        for route in ("A", "B", "neither")}
            for condition in CONDITIONS
        },
        "hard_constraint_choices": {
            condition: {
                "eligible": int((complete.condition.eq(condition) & complete.constraint_satisfaction.eq(1)).sum()),
                "ineligible": int((complete.condition.eq(condition) & complete.constraint_satisfaction.eq(0)).sum()),
                "neither": int((complete.condition.eq(condition) & complete.case_id.isin(CONTEXT_CASES)
                                & complete.selected_route.eq("neither")).sum()),
            }
            for condition in CONDITIONS
        },
        "by_condition": by_condition,
        "paired_median_differences": differences,
    }


def plot_conditions(summary, metrics, limits, ylabel, target):
    fig, ax = plt.subplots(figsize=(9, 4.6), layout="constrained")
    x = np.arange(len(metrics))
    colors = ("#4b6280", "#91521e", "#20634f")
    for i, condition in enumerate(CONDITIONS):
        stats = [summary["by_condition"][condition][m] for m in metrics]
        label = f"{CONDITION_LABELS[i]} (n={summary['complete_participants']})"
        offset = (i - 1) * 0.22
        middle = np.array([item["median"] for item in stats], dtype=float)
        lo = np.array([item["q1"] for item in stats], dtype=float)
        hi = np.array([item["q3"] for item in stats], dtype=float)
        if np.isfinite(middle).any():
            ax.errorbar(x + offset, middle, yerr=[middle - lo, hi - middle], fmt="o", capsize=4,
                        label=label, color=colors[i])
        else:
            ax.plot([], [], "o", label=label, color=colors[i])
    if not summary["complete_participants"]:
        ax.text(.5, .5, "Awaiting complete participant responses", transform=ax.transAxes,
                ha="center", va="center", bbox={"facecolor": "white", "edgecolor": "#b6bfc4", "pad": 9})
    labels = [LABELS[m] for m in metrics]
    ax.set(xticks=x, xticklabels=labels, xlim=(-0.5, len(metrics) - 0.5), ylim=limits, ylabel=ylabel)
    if metrics == OBJECTIVE_METRICS:
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.tick_params(axis="x", rotation=15)
    ax.grid(axis="y", alpha=.24)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, 1.14), ncol=3, frameon=False)
    fig.savefig(target, dpi=150)
    plt.close(fig)


def plot_fidelity(summary, target):
    fig, ax = plt.subplots(figsize=(7.5, 4.8), layout="constrained")
    labels = ["Time semantics", "Risk semantics", "Preference", "Rule activation", "Score contributions",
              "Ranking", "Contrastive differences", "Uncertainty", "Passenger context", "Fallback"]
    stats = list(summary["checks"].values())
    failures = [item["errors"] for item in stats]
    ax.barh(labels, failures, color="#91521e")
    for index, item in enumerate(stats):
        ax.annotate(f'{item["errors"]:,} / {item["evaluated"]:,} checked',
                    (item["errors"], index), xytext=(5, 0), textcoords="offset points", va="center")
    ax.set(xlabel="Failed checks", xlim=(0, max(failures, default=0) * 1.25 + 1),
           title="C1 explanation fidelity by check")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=.24)
    fig.savefig(target, dpi=150)
    plt.close(fig)
