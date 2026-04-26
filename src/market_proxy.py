"""
Market Proxy Signal

Since raw racecard data does not contain market odds (SP/forecast),
we approximate market intelligence from signals that correlate with
public betting behaviour:

- Trainer 14-day win % (hot stables attract money)
- Jockey overall win % (star jockeys attract money)
- RTF (Ready To Run) — stable confidence indicator
- Recent wins (momentum attracts public)
- Top jockey bookings (big-name jockeys on non-favs = market move)

This acts as a proxy for "what the market knows" and is especially
useful for detecting when the model disagrees with public perception
(value bets).
"""

import numpy as np
import pandas as pd


def compute_market_proxy(df: pd.DataFrame) -> pd.Series:
    """
    Compute a [0, 1] market proxy score per horse.
    Higher = more public/market support.
    """
    proxy = pd.Series(0.0, index=df.index)
    components = []

    # Component 1: Trainer 14-day hot streak
    if "trainer_14_days_percent" in df.columns:
        trainer_pct = pd.to_numeric(df["trainer_14_days_percent"], errors="coerce").fillna(0) / 100.0
        proxy += trainer_pct.clip(0, 1) * 0.25
        components.append("trainer_14d")
    elif "trainer_win_rate_last14" in df.columns:
        proxy += df["trainer_win_rate_last14"].fillna(0).clip(0, 1) * 0.25
        components.append("trainer_14d")

    # Component 2: Jockey overall quality
    if "jockey_win_rate_ovr_pct" in df.columns:
        jockey_pct = df["jockey_win_rate_ovr_pct"].fillna(0)
        proxy += jockey_pct.clip(0, 1) * 0.25
        components.append("jockey_ovr")
    elif "jockey_win_rate" in df.columns:
        proxy += df["jockey_win_rate"].fillna(0).clip(0, 1) * 0.25
        components.append("jockey_ovr")

    # Component 3: RTF (Ready To Run) — stable confidence
    if "trainer_rtf" in df.columns:
        rtf = pd.to_numeric(df["trainer_rtf"], errors="coerce").fillna(50) / 100.0
        proxy += rtf.clip(0, 1) * 0.20
        components.append("rtf")

    # Component 4: Recent wins momentum
    if "wins_last_5" in df.columns:
        wins = df["wins_last_5"].fillna(0)
        proxy += wins.clip(0, 1) * 0.15
        components.append("wins_last5")

    # Component 5: Top3 rate momentum
    if "top3_rate_last_5" in df.columns:
        top3 = df["top3_rate_last_5"].fillna(0)
        proxy += top3.clip(0, 1) * 0.15
        components.append("top3_last5")

    # Normalize to [0, 1] if we have components
    if components:
        total_weight = 0.25 + 0.25 + 0.20 + 0.15 + 0.15
        proxy = (proxy / total_weight).clip(0, 1)

    return proxy


def add_market_proxy_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add market proxy score and race-relative market rank.
    Also flag 'value horses' = high model score, low market proxy.
    """
    df = df.copy()
    df["market_proxy_score"] = compute_market_proxy(df)

    # Race-relative market rank
    race_groups = df.groupby("race_id")
    df["market_proxy_rank"] = race_groups["market_proxy_score"].rank(
        ascending=False, method="min"
    ).fillna(99).astype(int)

    return df


if __name__ == "__main__":
    df = pd.DataFrame({
        "race_id": ["A", "A", "A"],
        "trainer_14_days_percent": [25.0, 10.0, 5.0],
        "jockey_win_rate_ovr_pct": [0.18, 0.12, 0.08],
        "trainer_rtf": [80, 60, 40],
        "wins_last_5": [0.4, 0.2, 0.0],
        "top3_rate_last_5": [0.8, 0.4, 0.2],
    })
    df = add_market_proxy_features(df)
    print(df[["race_id", "market_proxy_score", "market_proxy_rank"]])

