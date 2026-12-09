"""Run from the project checkout, e.g. python validation/semantic_sensitivity/run_sensitivity.py."""
import argparse
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
VARIANTS = {
    "V1": ((0, 5, 15), (0.5, 2, 5)),
    "V2": ((0, 3, 10), (0.5, 2, 5)),
    "V3": ((0, 8, 20), (0.5, 2, 5)),
    "V4": ((0, 5, 15), (0.25, 1, 3)),
    "V5": ((0, 5, 15), (1, 3, 8)),
}
PROFILES = ["time_first", "balanced", "reliability_first"]


def pairs(pool):
    left, right = [], []
    # Index supported scores, which have the same order as pool.positions.
    for block in pool.blocks:
        idx = np.searchsorted(pool.positions, block)
        i, j = np.triu_indices(len(idx), k=1)
        left.extend(idx[i])
        right.extend(idx[j])
    return np.asarray(left, dtype=int), np.asarray(right, dtype=int)


def relation(scores, left, right, tolerance):
    delta = scores[left] - scores[right]
    return (delta > tolerance).astype("int8") - (delta < -tolerance).astype("int8")


def heatmap(frame, path):
    data = frame.pivot(index="config", columns="profile", values="top1_agreement_pct")[PROFILES]
    fig, ax = plt.subplots(figsize=(7.7, 4.8))
    mesh = ax.imshow(data, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    ax.set(xticks=range(3), xticklabels=["Time-first", "Balanced", "Reliability-first"],
           yticks=range(5), yticklabels=["V1   Original", "V2   Stricter time", "V3   Tolerant time",
                                       "V4   Stricter risk", "V5   Tolerant risk"])
    ax.tick_params(length=0, pad=8)
    for y, row in enumerate(data.to_numpy()):
        for x, val in enumerate(row):
            ax.text(x, y, f"{val:.1f}%", ha="center", va="center",
                    color="white" if val > 64 else "#142e46", fontweight="bold")
    ax.set_title("Requests keeping the V1 recommendation", loc="left", pad=15, fontweight="bold")
    cbar = fig.colorbar(mesh, ax=ax, shrink=.85)
    cbar.set_label("Top-1 agreement (%)")
    fig.text(.5, .025, f"Biel/Bienne → Luzern   ·   {frame.n_requests.iloc[0]:,} comparable requests",
             ha="center", color="#394b58")
    fig.tight_layout(rect=[0,.055,1,1])
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def run(repo, out):
    sys.path.insert(0, str(repo))
    from src.scoring.fuzzy.inference import Sugeno
    from src.scoring.fuzzy.ranking import CandidatePool

    cfg = yaml.safe_load((repo / "configs/fuzzy_model_v1.yaml").read_text())
    base = Sugeno.from_config(cfg)
    assert (base.additional_time_minutes, base.risk_percent) == VARIANTS["V1"]
    path = repo / cfg["numeric_dir"]
    for name in ["requests.parquet", "candidate_routes.parquet"]:
        if sha256((path / name).read_bytes()).hexdigest() != cfg["numeric_sha256"][name]:
            raise ValueError(f"Frozen input differs from the configured hash: {name}")
    pool = CandidatePool(pd.read_parquet(path / "candidate_routes.parquet"),
                         pd.read_parquet(path / "requests.parquet"), cfg["score_tolerance"])
    valid = np.isin(pool.coverage, ["full", "partial"])
    rows = pool.table.iloc[pool.positions]
    refs = pd.read_parquet(repo / "results/fuzzy_scoring/route_scores.parquet")
    records, baselines = [], {}
    left, right = pairs(pool)
    key = ["request_id", "route_id"]
    for config, (time_knots, risk_knots) in VARIANTS.items():
        model = replace(base, additional_time_minutes=time_knots, risk_percent=risk_knots)
        tm, rm = pool.memberships(model)
        for profile in PROFILES:
            scores = model.scores(tm, rm, cfg["preference_profiles"][profile])
            winners = pool.winners(scores)[valid]
            order = relation(scores, left, right, pool.tolerance)
            if config == "V1":
                # Baseline guard checks every score and every selected route, independently of aggregates.
                saved = refs.loc[refs.preference_profile.eq(profile)].set_index(key)
                aligned = saved.loc[pd.MultiIndex.from_frame(rows[key])]
                np.testing.assert_allclose(scores, aligned.fuzzy_suitability, rtol=0, atol=pool.tolerance)
                frozen = set(aligned.index[aligned.is_recommended])
                actual = set(pool.table.iloc[winners][key].itertuples(index=False, name=None))
                if actual != frozen:
                    raise AssertionError(f"V1 choices differ from the saved {profile} choices")
                baselines[profile] = winners, order
            original, reference_order = baselines[profile]
            selected = pool.table.iloc[winners]
            strict = (reference_order != 0) & (order != 0)
            flips = int(np.sum(reference_order * order == -1))
            changed = int(np.sum(original != winners))
            n = len(winners)
            violations = int(pool.pareto[winners].sum())
            records.append(dict(config=config, profile=profile,
                time_knots_min="/".join(map(str,time_knots)), risk_knots_pct="/".join(map(str,risk_knots)),
                n_requests=n, n_candidates=len(rows), changed_requests=changed,
                top1_agreement_pct=100*(n-changed)/n, total_pairs=len(order),
                strict_in_both=int(strict.sum()), reversed_pairs=flips,
                ranking_flip_pct=100*flips/strict.sum() if strict.any() else np.nan,
                tied_only_v1=int(np.sum((reference_order==0)&(order!=0))),
                tied_only_variant=int(np.sum((reference_order!=0)&(order==0))),
                tied_both=int(np.sum((reference_order==0)&(order==0))),
                mean_extra_min=selected.additional_time_minutes.mean(),
                mean_risk_pct=100*selected.predicted_risk.mean(),
                pareto_violations=violations, pareto_violation_pct=100*violations/n))
    out.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(records)
    frame.to_csv(out/"membership_sensitivity.csv", index=False, float_format="%.9f")
    heatmap(frame, out/"sensitivity_heatmap.png")
    print(frame[["config","profile","changed_requests","top1_agreement_pct","ranking_flip_pct",
                 "mean_extra_min","mean_risk_pct","pareto_violations"]].to_string(index=False))
    print("Coverage:", pd.Series(pool.coverage).value_counts().to_dict(),
          "date range:", pool.requests.service_date.min(), pool.requests.service_date.max())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=HERE.parents[1])
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    run(args.repo.resolve(), args.out)
