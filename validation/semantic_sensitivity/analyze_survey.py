"""Convert a Google Forms CSV export into a de-identified response table and descriptive counts."""
import argparse
import csv
from collections import Counter
from pathlib import Path
import re

KEYS = [f"Q{i}" for i in range(1, 11)]
TIME = ["Short", "Moderate", "Long"]
RISK = ["Low", "Medium", "High"]
PREF = ["Time-first", "Balanced", "Reliability-first"]
CHOICE = ["A", "B", "Both acceptable"]
OPTIONS = [TIME]*4 + [RISK]*4 + [PREF, CHOICE]
VALUES = [2, 5, 10, 15, 0.5, 2, 5, 10]


ZH = dict(zip(["短", "适中", "长", "低", "中", "高", "时间优先", "两者兼顾", "可靠性优先", "两条路线都可以"],
              TIME + RISK + PREF + ["Both acceptable"]))


def v1_labels(index):
    x = VALUES[index]
    a, b, c = (0, 5, 15) if index < 4 else (0.5, 2, 5)
    left = max(0, min(1, (b-x)/(b-a)))
    right = max(0, min(1, (x-b)/(c-b)))
    weights = [left, 1-left-right, right]
    return [s for s,w in zip(OPTIONS[index], weights) if abs(w-max(weights)) < 1e-12]


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        out = csv.DictWriter(f, fieldnames=fields)
        out.writeheader()
        out.writerows(rows)


def read_responses(raw):
    with raw.open(encoding="utf-8-sig", newline="") as f:
        src = csv.DictReader(f)
        columns = {}
        for col in src.fieldnames or []:
            match = re.match(r"^(?:Q(10|[1-9])(?:\.|$)|第(10|[1-9])题)", col.strip())
            if match:
                key = "Q" + (match.group(1) or match.group(2))
                if key in columns:
                    raise ValueError(f"Duplicate question: {key}")
                columns[key] = col
        if set(columns) != set(KEYS):
            raise ValueError("Expected one column for each of Q1–Q10 in the Forms export")
        rows = []
        for n, original in enumerate(src, 2):
            row = {}
            for i, key in enumerate(KEYS):
                answer = (original[columns[key]] or "").split("／")[0].split(" · ")[0].strip()
                answer = ZH.get(answer, answer)
                if answer not in OPTIONS[i]:
                    raise ValueError(f"Missing or unknown answer in row {n}, {key}: {answer!r}")
                row[key] = answer
            rows.append(row)
    return rows


def analyze(inputs, dest):
    paths = [inputs] if isinstance(inputs, Path) else inputs
    rows = [row for path in paths for row in read_responses(path)]
    dest.mkdir(parents=True, exist_ok=True)
    write_csv(dest/"semantic_survey.csv", KEYS, rows)
    N = len(rows)
    summary = []
    for i, key in enumerate(KEYS):
        counts = Counter(r[key] for r in rows)
        modes = [a for a in OPTIONS[i] if counts[a]==max(counts.values())] if N else []
        fuzzy = v1_labels(i) if i < 8 else []
        matches = sum(counts[a] for a in fuzzy)
        for answer in OPTIONS[i]:
            summary.append(dict(question=key, option=answer, respondents=N, count=counts[answer],
                share_pct=round(100*counts[answer]/N, 2) if N else "",
                human_modes="|".join(modes), v1_modes="|".join(fuzzy),
                agreement_count=matches if i<8 and N else "",
                agreement_pct=round(100*matches/N, 2) if i<8 and N else ""))
    write_csv(dest/"survey_item_summary.csv", list(summary[0]), summary)
    tab = Counter((r["Q9"],r["Q10"]) for r in rows)
    cross = [dict(preference=p,route_choice=c,count=tab[p,c]) for p in PREF for c in CHOICE]
    write_csv(dest/"preference_by_route.csv", list(cross[0]), cross)
    print(f"{N} complete responses. Q3 accepts both Moderate and Long as dominant V1 categories.")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("google_forms_csv", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True,
                        help="Private results folder for respondent-level data and summaries")
    args = parser.parse_args()
    analyze(args.google_forms_csv, args.out)
