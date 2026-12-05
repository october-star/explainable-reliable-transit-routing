"""Diagnose frozen Fuzzy V1 anchors without fitting or changing the model."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from src.risk.prepare_dataset import ROOT, sha256
from src.scoring.fuzzy.inference import RISK_TERMS, TIME_TERMS, Sugeno, partition
from src.scoring.fuzzy.ranking import CandidatePool


def check_partition(knots, domain_max):
    anchors = np.asarray(knots)
    epsilon = min(np.diff(anchors)) * 1e-6
    grid = np.r_[np.linspace(0, domain_max, 10001), anchors, anchors - epsilon, anchors + epsilon]
    degrees = partition(grid, knots)
    checks = {
        "bounded": bool(((degrees >= 0) & (degrees <= 1)).all()),
        "normalized": bool(np.allclose(degrees.sum(axis=1), 1, atol=1e-12, rtol=0)),
        "covered": bool((degrees.max(axis=1) > 0).all()),
        "anchors": bool(np.array_equal(partition(anchors, knots), np.eye(3))),
        "continuous_at_knots": bool(np.max(np.abs(partition(anchors - epsilon, knots)
                                                 - partition(anchors + epsilon, knots))) <= 2e-6),
        "boundaries": bool(np.array_equal(partition([0, domain_max], knots), np.eye(3)[[0, 2]])),
    }
    if not all(checks.values()):
        raise ValueError(f"Membership consistency failure: {checks}")
    return checks


def shoulder_collisions(frame, values, knots):
    """Count requests with distinct inputs collapsed at either shoulder."""
    distinct = pd.DataFrame({"request": frame.request_id.to_numpy(), "value": values})
    comparable = distinct.groupby("request").value.nunique().gt(1)
    lower = distinct.loc[distinct.value.le(knots[0])].groupby("request").value.nunique().gt(1)
    upper = distinct.loc[distinct.value.ge(knots[2])].groupby("request").value.nunique().gt(1)
    lower_requests = set(lower.index[lower])
    upper_requests = set(upper.index[upper])
    return int(comparable.sum()), len(lower_requests), len(upper_requests), len(lower_requests | upper_requests)


def distribution(frame, column, scale, knots, terms, eligible_count, risk_axis=False):
    values = frame[column].to_numpy() * scale
    stats = {"n": len(values), "eligible_n": eligible_count,
             "coverage": len(values) / eligible_count if eligible_count else np.nan}
    if not len(values):
        return values, stats
    for name, quantile in (("min", 0), ("p25", .25), ("p50", .5), ("p75", .75),
                           ("p90", .9), ("p95", .95), ("max", 1)):
        stats[name] = np.quantile(values, quantile)
    stats["mean"] = values.mean()
    low, middle, high = knots
    bands = (values <= low,
             (values > low) & (values <= middle if risk_axis else values < middle),
             (values > middle if risk_axis else values >= middle) & (values < high),
             values >= high)
    for index, mask in enumerate(bands):
        stats[f"band_{index + 1}_count"] = int(mask.sum())
        stats[f"band_{index + 1}_share"] = mask.mean()
    for term, mean in zip(terms, partition(values, knots).mean(axis=0)):
        stats[f"mean_{term.lower()}"] = mean
    comparable, lower, upper, either = shoulder_collisions(frame, values, knots)
    stats.update(comparable_requests=comparable, lower_collision_requests=lower,
                 upper_collision_requests=upper, collision_requests=either,
                 collision_rate=either / comparable if comparable else np.nan)
    return values, stats


def plot_distribution(values, knots, xlabel, path, *, risk_axis=False):
    fig, axis = plt.subplots(figsize=(8, 4))
    if len(values):
        weights = np.full(len(values), 100 / len(values))
        axis.hist(values, bins=50, weights=weights, color="#406b8c", rwidth=.93)
    else:
        axis.text(.5, .5, "No valid observations", transform=axis.transAxes, ha="center")
    for knot, color in zip(knots, ("#16804f", "#ad6200", "#b83434")):
        if not risk_axis and knot == 0:
            continue
        suffix = "%" if risk_axis else " min"
        axis.axvline(knot, color=color, linestyle="--", linewidth=1.3)
        axis.annotate(f"{knot:g}{suffix}", (knot, 1), xycoords=axis.get_xaxis_transform(),
                      xytext=(0, 5), textcoords="offset points", ha="center", color=color)
    axis.set(xlabel=xlabel, ylabel="Candidates per bin (%)")
    if not risk_axis:
        axis.set_xlim(left=0)
    axis.spines[["top", "right"]].set_visible(False)
    axis.set_axisbelow(True)
    axis.grid(axis="y", alpha=.18)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def load_frozen_pool(config_path):
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    model = Sugeno.from_config(config)
    upstream = ROOT / config["numeric_dir"]
    filenames = ("candidate_routes.parquet", "requests.parquet")
    for name in filenames:
        if sha256(upstream / name) != config["numeric_sha256"][name]:
            raise ValueError(f"Frozen input has changed: {name}")
    candidates, requests = (pd.read_parquet(upstream / name) for name in filenames)
    pool = CandidatePool(candidates, requests, config["score_tolerance"])
    return model, pool


def run(config_path, output):
    model, pool = load_frozen_pool(config_path)
    eligible = pool.table.loc[pool.table.additional_time_minutes.notna()]
    supported = pool.table.loc[pool.supported]
    axes = (
        ("time", eligible, "additional_time_minutes", 1, model.additional_time_minutes, TIME_TERMS,
         "Additional travel time (minutes)"),
        ("risk", supported, "predicted_risk", 100, model.risk_percent, RISK_TERMS,
         "M2b predicted timing risk (%)"),
    )
    output.mkdir(parents=True, exist_ok=False)
    report = [
        "# Fuzzy V1 membership validation", "",
        f"Frozen config SHA-256: `{sha256(config_path)}`.", "",
        f"Frozen Numeric test pool: {len(pool.requests):,} requests, {len(eligible):,} eligible request–route rows; "
        f"{len(supported):,} supported M2b predictions.", "",
        "Time is relative to the fastest eligible route per request, including routes without predictions. "
        "Unsupported risk is excluded from the risk distribution, not set to zero.", "",
        "This is exploratory diagnosis of frozen V1, not tuning or an independent validation of new anchors.", "",
    ]
    rows = []
    for name, frame, column, scale, knots, terms, xlabel in axes:
        checks = check_partition(knots, 100 if name == "risk" else max(knots[-1] + 1, 180))
        values, stats = distribution(frame, column, scale, knots, terms, len(eligible), name == "risk")
        rows.append({"axis": name, **stats, **checks})
        plot_distribution(values, knots, xlabel, output / f"{name}_distribution.png", risk_axis=name == "risk")
        report.extend([f"## {xlabel}", "", f"Anchors: {', '.join(map(str, knots))}. "
                       "Boundedness, normalization, coverage, anchors, continuity near knots, and boundaries passed.",
                       "", f"![Distribution]({name}_distribution.png)", ""])
        if len(values):
            report.extend([
                f"Median: {stats['p50']:.3g}; P95: {stats['p95']:.3g}. "
                f"Lower/upper saturation: {stats['band_1_share']:.2%} / {stats['band_4_share']:.2%}.",
                f"Band counts (low to high): {', '.join(str(stats[f'band_{i}_count']) for i in range(1, 5))}.",
                "Mean membership: " + ", ".join(f"{term} {stats[f'mean_{term.lower()}']:.3f}" for term in terms) + ".",
                f"Distinct values collapse at a shoulder in {stats['collision_requests']:,} of "
                f"{stats['comparable_requests']:,} requests with at least two distinct values "
                f"(lower: {stats['lower_collision_requests']:,}; upper: {stats['upper_collision_requests']:,}).", "",
            ])
        else:
            report.extend(["No valid observations; anchor suitability cannot be evaluated.", ""])
    report.extend([
        "## Interpretation", "",
        "Bands use the anchors shown above. The middle anchor belongs to band 3 for time "
        "and band 2 for risk. Both shoulder endpoints are included in their respective outer bands.", "",
        "Shoulder collisions diagnose loss of discrimination on one axis, not ties in the complete Fuzzy score. "
        "Retain V1 as the reference. Consider alternative anchors only if the observed collisions matter "
        "for route choices; validate any alternative on independent dates. These data do not establish "
        "what passengers subjectively consider short or high risk.", "",
    ])
    pd.DataFrame(rows).to_csv(output / "membership_distribution.csv", index=False)
    (output / "membership_validation_report.md").write_text("\n".join(report), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/fuzzy_model_v1.yaml")
    parser.add_argument("--output", type=Path, default=ROOT / "results/membership_validation")
    args = parser.parse_args()
    run(args.config, args.output)


if __name__ == "__main__":
    main()
