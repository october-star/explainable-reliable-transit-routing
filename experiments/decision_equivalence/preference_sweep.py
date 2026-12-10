"""Measure Fuzzy–Crisp recommendation changes over a fixed A/B route pair."""

import numpy as np

from .score_decomposition import score_pairs


def margin_metrics(table, near_tie_points, weights=None):
    fuzzy = table[["fuzzy_score_a", "fuzzy_score_b"]].to_numpy()
    crisp = table[["crisp_score_a", "crisp_score_b"]].to_numpy()
    mask_fuzzy = table.fuzzy_margin.abs() <= near_tie_points + 1e-12
    mask_crisp = table.crisp_margin.abs() <= near_tie_points + 1e-12
    if weights is None:
        weights = np.ones(len(table), dtype=int)

    def count(mask):
        return int(np.dot(weights, mask))

    n = int(weights.sum())
    agreement = count(table.decision_agreement)
    return {
        "comparisons": n,
        "score_mae": float(np.average(np.abs(fuzzy - crisp).mean(axis=1), weights=weights)),
        "mean_abs_margin_difference": float(np.average(table.abs_margin_difference, weights=weights)),
        "ranking_agreement_count": count(table.ranking_agreement),
        "ranking_agreement": count(table.ranking_agreement) / n,
        "decision_agreement_count": agreement,
        "decision_agreement": agreement / n,
        "decision_divergence_count": n - agreement,
        "decision_divergence_rate": (n - agreement) / n,
        "fuzzy_near_tie_count": count(mask_fuzzy),
        "fuzzy_near_tie_rate": count(mask_fuzzy) / n,
        "crisp_near_tie_count": count(mask_crisp),
        "crisp_near_tie_rate": count(mask_crisp) / n,
    }


def switch_points(model, pool, sweep):
    """Find every sampled switch and refine its bracket with the actual chooser."""
    memberships = pool.memberships(model)
    route_ids = pool.table.route_id.to_numpy()
    points = {}
    for name, crisp in (("fuzzy", False), ("crisp", True)):
        field = f"{name}_choice"
        switches = np.flatnonzero(sweep[field].to_numpy()[1:] != sweep[field].to_numpy()[:-1]) + 1
        points[name] = []
        for i in switches:
            before, after = sweep.iloc[i - 1], sweep.iloc[i]
            left = float(before.preference_u)
            right = float(after.preference_u)
            for _ in range(45):
                middle = (left + right) / 2
                scores = model.scores(*memberships, middle, crisp=crisp)
                winner = route_ids[pool.winners(scores)[0]]
                if winner == before[field]:
                    left = middle
                else:
                    right = middle
            points[name].append({
                "from": before[field], "to": after[field],
                "last_grid_u_before": float(before.preference_u),
                "first_grid_u_after": float(after.preference_u),
                "switch_u_estimate": (left + right) / 2,
            })
    return points


def sweep_preferences(model, pool, points=201):
    sweep = score_pairs(model, pool, np.linspace(0, 1, points))
    return sweep, switch_points(model, pool, sweep)
