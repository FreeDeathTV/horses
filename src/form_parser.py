"""
Form Parser

Parses coded form strings (e.g. '33155P', '2-1140', 'F-1315') into
numeric recent-performance metrics.

Non-completion codes
------------------
P = Pulled up
U = Unseated
F = Fell
R = Refused
B = Brought down
S = Slipped up
K = Kept in
L = Left at start
dash '-' = Separator between seasons
"""

import re
from typing import List, Optional, Tuple

NON_COMPLETION_CODES = {"P", "U", "F", "R", "B", "S", "K", "L"}


def tokenize_form(form: str) -> List[str]:
    """Split form string into individual run tokens."""
    if not form or not isinstance(form, str):
        return []
    # Replace season separators with nothing and split into chars/numbers
    tokens = []
    # Some forms have dashes or slashes as separators
    cleaned = form.replace("-", "").replace("/", "").replace(" ", "")
    for token in re.findall(r"\d|.", cleaned):
        tokens.append(token)
    return tokens


def parse_positions(tokens: List[str]) -> Tuple[List[int], int]:
    """
    Convert tokens into numeric positions and a non-completion count.
    Returns (positions, non_completions).
    """
    positions = []
    non_completions = 0
    for tok in tokens:
        if tok.isdigit():
            positions.append(int(tok))
        elif tok.upper() in NON_COMPLETION_CODES:
            non_completions += 1
        # else ignore (e.g. '#', '?', 'A', etc.)
    return positions, non_completions


def compute_form_metrics(form: Optional[str]) -> dict:
    """
    Parse a form string into meaningful metrics.

    Returns
    -------
    dict with keys:
        - avg_finish_last_3
        - avg_finish_last_5
        - wins_last_5
        - top3_rate_last_5
        - std_finish_last_5
        - non_completions_last_5
        - total_runs_parsed
        - recent_form_trend  (last finish - avg of previous 2, lower = better)
        - form_trajectory_score (composite: trend + peak + recency)
        - form_peak_indicator (last run = best of last 5? 1/0)
        - last_run_position (most recent finish position)
        - consistency_score (inverse std dev, higher = more consistent)
    """
    tokens = tokenize_form(form or "")
    if not tokens:
        return {
            "avg_finish_last_3": 0.0,
            "avg_finish_last_5": 0.0,
            "wins_last_5": 0.0,
            "top3_rate_last_5": 0.0,
            "std_finish_last_5": 0.0,
            "non_completions_last_5": 0,
            "total_runs_parsed": 0,
            "recent_form_trend": 0.0,
            "form_trajectory_score": 0.0,
            "form_peak_indicator": 0,
            "last_run_position": 99,
            "consistency_score": 0.0,
        }

    # Reverse so most recent is first
    positions, non_completions = parse_positions(tokens[::-1])
    total_runs = len(positions)

    if total_runs == 0:
        return {
            "avg_finish_last_3": 0.0,
            "avg_finish_last_5": 0.0,
            "wins_last_5": 0.0,
            "top3_rate_last_5": 0.0,
            "std_finish_last_5": 0.0,
            "non_completions_last_5": non_completions,
            "total_runs_parsed": 0,
            "recent_form_trend": 0.0,
            "form_trajectory_score": 0.0,
            "form_peak_indicator": 0,
            "last_run_position": 99,
            "consistency_score": 0.0,
        }

    last_3 = positions[:3]
    last_5 = positions[:5]

    avg_last_3 = sum(last_3) / len(last_3)
    avg_last_5 = sum(last_5) / len(last_5)

    wins_5 = sum(1 for p in last_5 if p == 1)
    top3_5 = sum(1 for p in last_5 if p <= 3)

    wins_rate = wins_5 / len(last_5)
    top3_rate = top3_5 / len(last_5)

    # Std dev for consistency
    if len(last_5) > 1:
        variance = sum((p - avg_last_5) ** 2 for p in last_5) / len(last_5)
        std_5 = variance ** 0.5
    else:
        std_5 = 0.0

    # Consistency score: higher = more consistent (low std dev = good)
    consistency_score = 1.0 / (1.0 + std_5)

    # Trend: last finish vs average of previous 2 (negative = improving)
    if len(positions) >= 3:
        prev_avg = sum(positions[1:3]) / 2
        trend = positions[0] - prev_avg
    elif len(positions) == 2:
        trend = positions[0] - positions[1]
    else:
        trend = 0.0

    # Last run position
    last_run_position = positions[0]

    # Peak indicator: was last run the best of last 5?
    form_peak_indicator = 1 if (len(last_5) >= 2 and last_run_position == min(last_5)) else 0

    # Trajectory score: composite of trend (negative = good), peak indicator, recency bonus
    # Normalize trend to [-1, 1] range roughly, then invert so higher = better
    trend_component = -trend / 10.0  # negative trend means improving
    peak_component = form_peak_indicator * 0.3
    recency_bonus = 1.0 / max(last_run_position, 1) * 0.3  # better last run = higher
    form_trajectory_score = max(0.0, min(1.0, trend_component + peak_component + recency_bonus))

    return {
        "avg_finish_last_3": round(avg_last_3, 2),
        "avg_finish_last_5": round(avg_last_5, 2),
        "wins_last_5": round(wins_rate, 2),
        "top3_rate_last_5": round(top3_rate, 2),
        "std_finish_last_5": round(std_5, 2),
        "non_completions_last_5": min(non_completions, len(tokens)),
        "total_runs_parsed": total_runs,
        "recent_form_trend": round(trend, 2),
        "form_trajectory_score": round(form_trajectory_score, 3),
        "form_peak_indicator": form_peak_indicator,
        "last_run_position": last_run_position,
        "consistency_score": round(consistency_score, 3),
    }


def parse_dict_string(s: Optional[str]) -> dict:
    """
    Parse stringified dicts like "{'runs': '9', 'wins': '1'}" into actual dict.
    """
    if not s or not isinstance(s, str):
        return {}
    # Replace single quotes with double quotes for JSON compatibility
    try:
        import json
        clean = s.replace("'", '"')
        return json.loads(clean)
    except Exception:
        return {}


if __name__ == "__main__":
    # Sanity checks
    test_cases = [
        "33155P",
        "2-1140",
        "-24213",
        "F-1315",
        "F12430",
        "Apr-31",
        "1121F1",
        "",
        None,
    ]
    for tc in test_cases:
        print(f"{tc!r:20s} => {compute_form_metrics(tc)}")

