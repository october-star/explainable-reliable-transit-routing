"""Participant questions, answer key, and counterbalanced version schedule."""

from .stimuli import CONDITIONS

LIKERT = {
    "clarity": "The explanation is easy to understand.",
    "usefulness": "The explanation helps me compare the available routes.",
    "preference_alignment": "I understand how the recommendation relates to my needs.",
    "confidence": "The explanation helps me feel confident in making my own choice.",
    "autonomy": "I feel able to choose a different route if necessary.",
    "uncertainty_transparency": "The explanation clearly communicates the limitations of the risk estimate.",
}

OBJECTIVES = ("risk", "tradeoff", "preference", "uncertainty")
# In these items, the first answer is keyed. The published order is rotated below.
TRADEOFF = {
    "C01": ("What does choosing Route B instead of Route A change?",
            "It adds 4 minutes and lowers the estimated risk.", "It adds 22 minutes and lowers the estimated risk.",
            "It saves 4 minutes and raises the estimated risk."),
    "C02": ("How do the two listed routes compare?",
            "A is 4 minutes faster and has a slightly lower estimated risk.",
            "A is 4 minutes slower and has a much lower estimated risk.",
            "A is 4 minutes faster and has a slightly higher estimated risk."),
    "C03": ("What trade-off would you make by choosing Route B?",
            "Spend 6 more minutes to get a lower estimated risk.",
            "Spend 10 more minutes to get a lower estimated risk.",
            "Save 6 minutes and accept a higher estimated risk."),
    "C04": ("What does Route A offer for the longer trip?",
            "A lower estimated risk and enough spare time to reach the comfort target.",
            "A lower estimated risk but less planned spare time.",
            "A shorter trip and enough spare time to reach the comfort target."),
    "C05": ("What would you gain and give up by choosing Route B?",
            "More planned spare time and lower estimated risk, with 6 extra minutes of travel.",
            "More planned spare time and higher estimated risk, with 6 extra minutes of travel.",
            "Less planned spare time and lower estimated risk, with 6 fewer minutes of travel."),
    "C06": ("What does Route B offer in exchange for the added travel time?",
            "More spare time and lower estimated risk, but it exceeds the time budget.",
            "More spare time and lower estimated risk, and it stays within the time budget.",
            "Less spare time and higher estimated risk, but it stays within the time budget."),
}
PREFERENCE = {
    "C01": ("Why could Route B suit this reliability-first passenger?",
            "The estimated risk is lower and the extra time is small.",
            "Route B is the fastest listed route.",
            "Route B eliminates transfer disruptions."),
    "C02": ("Why does Route A suit the stated reliability preference?",
            "Its estimated risk is lower, even though the two risk estimates are close.",
            "Its planned spare time is larger, so the estimated risk is higher.",
            "Its estimated risk is exactly the same as Route B's."),
    "C03": ("Why might the passenger accept Route B's travel time?",
            "They prioritize reliability and Route B has a lower estimated risk.",
            "They prioritize travel time and Route B is faster.",
            "They require a guaranteed connection and Route B provides one."),
    "C04": ("How do the routes fit the luggage scenario?",
            "Both meet the required minimum; only A reaches the preferred target.",
            "Only A meets the required minimum; both reach the preferred target.",
            "Both reach the preferred target."),
    "C05": ("How does Route B fit the passenger's transfer-time needs?",
            "It meets the hard minimum but falls short of the preferred target.",
            "It fails the hard minimum but meets the preferred target.",
            "It meets both the hard minimum and the preferred target."),
    "C06": ("Which route meets both the required transfer buffer and the extra-time limit?",
            "Route A", "Route B", "Both routes"),
}


def question(prompt, alternatives, offset):
    offset %= len(alternatives)
    ordered = (*alternatives[offset:], *alternatives[:offset], "Not sure")
    # IDs describe displayed positions so they cannot reveal the keyed response.
    options = dict(zip(("a", "b", "c", "d"), ordered))
    return {"prompt": prompt, "options": options, "key": ("a", "b", "c")[-offset % 3]}


def questions(case, i):
    a, b = case["routes"]
    risk_options = ("Route A", "Route B") if a["predicted_risk"] < b["predicted_risk"] else ("Route B", "Route A")
    items = [
        ("Which route has the lower estimated timing risk?", *risk_options, "They have equal estimates"),
        TRADEOFF[case["id"]],
        PREFERENCE[case["id"]],
        ("Does a low estimate guarantee that the transfer will succeed?",
         "No. It estimates one way a transfer can fail.", "Yes, if the estimate is below 1%.",
         "Yes, if the planned spare time is above the standard minimum."),
    ]
    return {name: question(prompt, alternatives, i + j)
            for j, (name, (prompt, *alternatives)) in enumerate(zip(OBJECTIVES, items))}


def versions(cases):
    """Williams presentation order with an orthogonal three-condition rotation."""
    order = (0, 1, 5, 2, 4, 3)
    return {
        f"V{row + 1}": [
            {"case_id": cases[(position + row) % 6]["id"], "condition": CONDITIONS[(position + 2 * row) % 3]}
            for position in order
        ]
        for row in range(6)
    }
