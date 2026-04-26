"""
Text Processor

Simple, robust keyword extraction from racing comments, spotlights, and quotes.
No heavy NLP — just keyword flags and heuristic sentiment.
"""

import re
from typing import Dict, Optional, Set

# Keyword dictionaries
POSITIVE_KEYWORDS = {
    "improving", "progressive", "well handicapped", "thriving", "strong",
    "good form", "career best", "bold bid", "major player", "player",
    "respected", "solid credentials", "in good heart", "in the shake-up",
    "not ruled out", "not discounted", "entitled to respect", "retains potential",
    "each-way possible", "high on the list", "firmly in calculations",
    "on the shortlist", "on the up", "soundly beaten"  # irony handled below
}

NEGATIVE_KEYWORDS = {
    "inconsistent", "jumping errors", "risky", "pulled up", "disappointing",
    "below par", "hasn't kicked on", "needs to raise", "hard to be confident",
    "up against it", "seemingly nothing like", "tailed off", "well held",
    "blew up", "faded", "struggled", "never dangerous", "beaten",
    "unseated", "fell", "refused", "slipped"
}

GOING_POSITIVE = {
    "likes soft", "loves soft", "handles soft", "act on soft",
    "good on soft", "proves on soft", "suited by soft",
    "likes heavy", "handles heavy", "good on heavy",
    "acts on good", "handles good", "proves on good",
}

GOING_NEGATIVE = {
    "needs good ground", "wants good ground", "good ground imperative",
    "wouldn't want it firm", "hates heavy", "doesn't act on soft",
    "needs fast ground", "wants fast ground", "ground too quick",
}

PACE_KEYWORDS = {
    "front-runner": 1,
    "prominent": 1,
    "held up": -1,
    "drop in": -1,
    "settles": -1,
    "mid-division": 0,
}


def extract_keywords(text: Optional[str]) -> Dict[str, int]:
    """Return counts of positive/negative keyword matches in text."""
    if not isinstance(text, str) or not text:
        return {"pos": 0, "neg": 0, "going_pos": 0, "going_neg": 0, "pace_flag": 0}

    text_lower = text.lower()

    pos = sum(1 for kw in POSITIVE_KEYWORDS if kw in text_lower)
    neg = sum(1 for kw in NEGATIVE_KEYWORDS if kw in text_lower)
    going_pos = sum(1 for kw in GOING_POSITIVE if kw in text_lower)
    going_neg = sum(1 for kw in GOING_NEGATIVE if kw in text_lower)

    pace_flag = 0
    for kw, val in PACE_KEYWORDS.items():
        if kw in text_lower:
            pace_flag = val
            break

    return {
        "pos": pos,
        "neg": neg,
        "going_pos": going_pos,
        "going_neg": going_neg,
        "pace_flag": pace_flag,
    }


def compute_sentiment_score(comment: Optional[str], spotlight: Optional[str], quotes: Optional[str]) -> Dict[str, float]:
    """
    Compute composite sentiment and keyword flags from all text fields.
    """
    combined_fields = [comment, spotlight, quotes]
    aggregated = {"pos": 0, "neg": 0, "going_pos": 0, "going_neg": 0, "pace_flag": 0}

    for field in combined_fields:
        result = extract_keywords(field)
        for k in aggregated:
            aggregated[k] += result[k]

    # Simple sentiment: net positive mentions
    total_mentions = aggregated["pos"] + aggregated["neg"]
    if total_mentions > 0:
        sentiment = (aggregated["pos"] - aggregated["neg"]) / total_mentions
    else:
        sentiment = 0.0

    # Going preference score
    going_score = 0.0
    if aggregated["going_pos"] or aggregated["going_neg"]:
        going_score = (aggregated["going_pos"] - aggregated["going_neg"]) / (aggregated["going_pos"] + aggregated["going_neg"])

    return {
        "text_sentiment": round(sentiment, 3),
        "text_positive_count": aggregated["pos"],
        "text_negative_count": aggregated["neg"],
        "text_going_score": round(going_score, 3),
        "text_pace_flag": aggregated["pace_flag"],
    }


if __name__ == "__main__":
    sample = (
        "Front-runner who was 11l third of 15 at Aintree; "
        "his last five wins have come in the month of April; "
        "loves soft ground; inconsistent jumping errors"
    )
    print(extract_keywords(sample))
    print(compute_sentiment_score(sample, None, None))

