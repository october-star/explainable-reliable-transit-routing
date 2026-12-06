import csv
import json
from collections import Counter
from copy import deepcopy

import pandas as pd
import pytest

from src.context.run_experiment import DEFAULT_CONFIG, settings
from src.explanation.analysis import COLUMNS, read_responses, summarize
from src.explanation.audit import CHECKS, audit_stimulus
from src.explanation.questions import LIKERT, OBJECTIVES, questions, versions
from src.explanation.run_experiment import ARCHIVE_FILES, EXPECTED_CHOICES
from src.explanation.stimuli import CONDITIONS, boundary_cases, study_cases
from src.risk.prepare_dataset import ROOT
from src.scoring.fuzzy.inference import Sugeno


@pytest.fixture(scope="module")
def model_and_cases():
    config, numeric, fuzzy, profiles = settings(DEFAULT_CONFIG)
    source = json.loads((ROOT / ARCHIVE_FILES["ab_case"]).read_text())
    candidates = pd.read_parquet(ROOT / ARCHIVE_FILES["candidates"])
    cases = study_cases(candidates, source, numeric, fuzzy, config, profiles)
    boundaries = boundary_cases(source, numeric, fuzzy, config, profiles)
    for i, case in enumerate(cases):
        case["questions"] = questions(case, i)
    return Sugeno.from_config(fuzzy), fuzzy, cases, boundaries


def test_case_uses_frozen_rules_and_signed_contrast(model_and_cases):
    model, fuzzy, cases, _ = model_and_cases
    for case in cases:
        audit = audit_stimulus(case, model, fuzzy, EXPECTED_CHOICES[case["id"]])
        assert all(audit[key] is None or audit[key] for key in CHECKS)
    case = cases[0]
    b = next(route for route in case["routes"] if route["route"] == "B")
    assert b["time_memberships"] == pytest.approx({"Short": .2, "Moderate": .8, "Long": 0})
    assert b["risk_memberships"] == {"Low": 1, "Medium": 0, "High": 0}
    assert case["contrast"]["travel_time_minutes"] == 4
    assert case["contrast"]["slack_minutes"] == 22
    assert case["contrast"]["risk_pp"] == pytest.approx(-1.17431196)
    assert case["contrast"]["score_gap"] == pytest.approx(14.48861151)
    assert "R22" in case["contrastive_explanation"]
    assert "mostly moderate with some short" in case["explanations"]["E2"]

    bad = deepcopy(case)
    bad["contrast"]["risk_pp"] *= -1
    bad["explanations"]["E2"] = "A guaranteed successful transfer."
    audit = audit_stimulus(bad, model, fuzzy, EXPECTED_CHOICES["C01"])
    for key in ("risk_semantics", "contrast", "uncertainty"):
        assert not audit[key]


def test_c1_fallbacks_and_personal_constraints(model_and_cases):
    model, fuzzy, cases, boundaries = model_and_cases
    for case in boundaries:
        audit = audit_stimulus(case, model, fuzzy, EXPECTED_CHOICES[case["id"]])
        assert audit["fallback"]
        assert all(audit[key] is None or audit[key] for key in CHECKS)
    c04, c05, c06 = cases[3:]
    assert c04["contrast"]["comfort_score_delta"] > 0
    assert "score_gap" not in c05["contrast"]
    assert "tight transfer buffer" in c05["explanations"]["E2"]
    assert "budget" in c06["explanations"]["E2"]
    assert not next(route for route in c06["routes"] if route["route"] == "B")["within_budget"]


def test_versions_counterbalance_case_condition_position_and_predecessor(model_and_cases):
    *_, cases, _ = model_and_cases
    schedule = versions(cases)
    ids = {case["id"] for case in cases}
    for rows in schedule.values():
        assert {row["case_id"] for row in rows} == ids
        assert Counter(row["condition"] for row in rows) == dict.fromkeys(CONDITIONS, 2)
    for pos in range(6):
        assert {rows[pos]["case_id"] for rows in schedule.values()} == ids
        assert Counter(rows[pos]["condition"] for rows in schedule.values()) == dict.fromkeys(CONDITIONS, 2)
    pair_counts = Counter((before["case_id"], after["case_id"])
                          for rows in schedule.values() for before, after in zip(rows, rows[1:]))
    assert pair_counts == {(a, b): 1 for a in ids for b in ids if a != b}
    cells = Counter((row["case_id"], row["condition"]) for rows in schedule.values() for row in rows)
    assert cells == {(case_id, condition): 2 for case_id in ids for condition in CONDITIONS}


def test_participant_level_scoring_and_incomplete_block(model_and_cases, tmp_path):
    *_, cases, _ = model_and_cases
    by_id = {case["id"]: case for case in cases}
    schedule = versions(cases)
    fixture = tmp_path / "synthetic_responses.csv"
    with fixture.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS)
        writer.writeheader()
        for participant, version, count in [("P001", "V1", 6), ("P002", "V2", 6), ("P003", "V3", 1)]:
            for position, assignment in enumerate(schedule[version][:count], 1):
                case = by_id[assignment["case_id"]]
                condition = assignment["condition"]
                keys = {key: case["questions"][key]["key"] if condition == "E2" else "d" for key in OBJECTIVES}
                writer.writerow(dict(participant_id=participant, version=version, position=position,
                                     **assignment, response_time_seconds=12.5, **keys,
                                     selected_route=case["recommendation"], reason='Test, with "quotes".',
                                     **dict.fromkeys(LIKERT, 4 if condition == "E2" else 2)))
    records = read_responses([fixture], cases, schedule)
    summary = summarize(records)
    assert summary["complete_participants"] == 2
    assert summary["excluded_incomplete_participants"] == 1
    primary = summary["paired_median_differences"]["E2_minus_E1"]
    assert primary["comprehension"] == {"n": 2, "median": 1., "q1": 1., "q3": 1.}
    assert primary["usefulness"]["median"] == 2
    assert summary["by_condition"]["E0"]["response_time_seconds"]["median"] == 12.5
    assert summarize([])["by_condition"]["E0"]["clarity"]["median"] is None
    with pytest.raises(ValueError, match="Duplicate task"):
        summarize(records + [records[0]])
