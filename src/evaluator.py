"""
Evaluator — Betting-Focused Model Metrics

This module provides evaluation functions tailored to horse racing as a
betting problem, not just a classification problem.

Key insight: AUC = 0.985 means the model is learning the market (SP).
A healthy betting model should have AUC = 0.60–0.70.
"""

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score


def compute_roi_vs_sp(
    df: pd.DataFrame,
    stake: float = 1.0,
    top_n: int = 1,
    prob_col: str = "model_probability",
    sp_col: str = "sp_decimal",
    is_winner_col: str = "is_winner",
) -> Dict:
    """
    Simulate level-stakes win betting on the model's top-N picks per race.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain race_id, model probabilities, SP decimal odds, and winner flag.
    stake : float
        Bet size per selection.
    top_n : int
        Number of horses to back per race (e.g. 1 = top pick only).
    prob_col : str
        Column with model probability.
    sp_col : str
        Column with decimal starting price.
    is_winner_col : str
        Column with binary winner indicator.

    Returns
    -------
    dict with keys: n_bets, n_wins, win_rate, total_staked, total_return, roi,
                    avg_odds, profit_per_bet
    """
    if prob_col not in df.columns:
        raise ValueError(f"Probability column '{prob_col}' not found")
    if sp_col not in df.columns:
        raise ValueError(f"SP column '{sp_col}' not found (needed for ROI)")
    if is_winner_col not in df.columns:
        raise ValueError(f"Winner column '{is_winner_col}' not found")

    # Filter to rows with valid SP and target
    valid = df[[sp_col, is_winner_col, prob_col, "race_id"]].dropna().copy()
    if len(valid) == 0:
        return {
            "n_bets": 0,
            "n_wins": 0,
            "win_rate": 0.0,
            "total_staked": 0.0,
            "total_return": 0.0,
            "roi": 0.0,
            "avg_odds": 0.0,
            "profit_per_bet": 0.0,
        }

    # Pick top-N per race by model probability
    valid["_rank"] = valid.groupby("race_id")[prob_col].rank(ascending=False, method="min")
    bets = valid[valid["_rank"] <= top_n].copy()

    n_bets = len(bets)
    n_wins = int(bets[is_winner_col].sum())
    win_rate = n_wins / n_bets if n_bets > 0 else 0.0

    total_staked = n_bets * stake
    # Return = stake * decimal_odds for each winner
    total_return = (bets[is_winner_col] * bets[sp_col] * stake).sum()
    roi = (total_return - total_staked) / total_staked if total_staked > 0 else 0.0
    avg_odds = bets[sp_col].mean()
    profit_per_bet = (total_return - total_staked) / n_bets if n_bets > 0 else 0.0

    return {
        "n_bets": int(n_bets),
        "n_wins": int(n_wins),
        "win_rate": float(win_rate),
        "total_staked": float(total_staked),
        "total_return": float(total_return),
        "roi": float(roi),
        "avg_odds": float(avg_odds),
        "profit_per_bet": float(profit_per_bet),
    }


def compute_calibration(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> Dict:
    """
    Compute reliability diagram data for probability calibration.

    Returns bin edges, predicted probabilities, actual frequencies, and counts.
    """
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=n_bins, strategy="uniform")

    # Also compute bin counts manually for completeness
    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_indices = np.digitize(y_prob, bin_edges[1:-1])
    bin_counts = np.bincount(bin_indices, minlength=n_bins)

    return {
        "prob_true": prob_true.tolist(),
        "prob_pred": prob_pred.tolist(),
        "bin_counts": bin_counts.tolist(),
        "n_bins": n_bins,
        "mean_predicted_prob": float(y_prob.mean()),
        "actual_positive_rate": float(y_true.mean()),
    }


def compute_edge_stats(
    df: pd.DataFrame,
    prob_col: str = "model_probability",
    implied_col: str = "implied_prob",
    is_winner_col: str = "is_winner",
) -> Dict:
    """
    Compare model probabilities against market-implied probabilities.

    Edge = model_prob - implied_prob
    Positive edge means model thinks horse is more likely than market suggests.
    """
    if prob_col not in df.columns:
        raise ValueError(f"Model probability column '{prob_col}' not found")
    if implied_col not in df.columns:
        raise ValueError(f"Implied probability column '{implied_col}' not found")

    valid = df[[prob_col, implied_col, is_winner_col]].dropna().copy()
    if len(valid) == 0:
        return {
            "n_horses": 0,
            "mean_edge": 0.0,
            "median_edge": 0.0,
            "std_edge": 0.0,
            "mean_edge_winners": 0.0,
            "mean_edge_losers": 0.0,
            "pct_positive_edge": 0.0,
            "value_bet_count": 0,
        }

    valid["edge"] = valid[prob_col] - valid[implied_col]

    winners = valid[valid[is_winner_col] == 1]
    losers = valid[valid[is_winner_col] == 0]

    return {
        "n_horses": int(len(valid)),
        "mean_edge": float(valid["edge"].mean()),
        "median_edge": float(valid["edge"].median()),
        "std_edge": float(valid["edge"].std()),
        "mean_edge_winners": float(winners["edge"].mean()) if len(winners) > 0 else 0.0,
        "mean_edge_losers": float(losers["edge"].mean()) if len(losers) > 0 else 0.0,
        "pct_positive_edge": float((valid["edge"] > 0).mean()),
        "value_bet_count": int((valid["edge"] > 0.05).sum()),
    }


def flag_value_bets(
    df: pd.DataFrame,
    prob_col: str = "model_probability",
    implied_col: str = "implied_prob",
    threshold: float = 0.05,
) -> pd.DataFrame:
    """
    Add a 'value_bet' flag to DataFrame where model_prob > implied_prob + threshold.

    Returns copy of df with 'edge' and 'value_bet' columns added.
    """
    df = df.copy()
    if prob_col in df.columns and implied_col in df.columns:
        df["edge"] = df[prob_col] - df[implied_col]
        df["value_bet"] = df["edge"] > threshold
    else:
        df["edge"] = np.nan
        df["value_bet"] = False
    return df


def evaluate_betting_model(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    df_results: pd.DataFrame = None,
    n_bins: int = 10,
) -> Dict:
    """
    Comprehensive betting model evaluation.

    Returns classification metrics + betting metrics + calibration data.
    """
    metrics = {
        "auc": float(roc_auc_score(y_true, y_prob)),
        "log_loss": float(log_loss(y_true, y_prob)),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "n_samples": int(len(y_true)),
        "positive_rate": float(y_true.mean()),
        "mean_prob": float(y_prob.mean()),
    }

    # Calibration
    metrics["calibration"] = compute_calibration(y_true, y_prob, n_bins=n_bins)

    # Betting metrics (if results DataFrame provided with SP)
    if df_results is not None:
        if "sp_decimal" in df_results.columns and "is_winner" in df_results.columns:
            # Add probabilities to results df temporarily
            tmp = df_results.copy()
            tmp["_model_prob"] = y_prob
            metrics["roi_top1"] = compute_roi_vs_sp(tmp, top_n=1, prob_col="_model_prob")
            metrics["roi_top2"] = compute_roi_vs_sp(tmp, top_n=2, prob_col="_model_prob")

        if "implied_prob" in df_results.columns:
            tmp = df_results.copy()
            tmp["_model_prob"] = y_prob
            metrics["edge_stats"] = compute_edge_stats(
                tmp, prob_col="_model_prob", implied_col="implied_prob"
            )

    return metrics


def print_betting_report(metrics: Dict) -> None:
    """Pretty-print betting model evaluation report."""
    print("\n" + "=" * 60)
    print("BETTING MODEL EVALUATION REPORT")
    print("=" * 60)

    print(f"\nClassification Metrics:")
    print(f"  AUC:              {metrics.get('auc', 0):.4f}")
    print(f"  Log Loss:         {metrics.get('log_loss', 0):.4f}")
    print(f"  Brier Score:      {metrics.get('brier', 0):.4f}")
    print(f"  Samples:          {metrics.get('n_samples', 0):,}")
    print(f"  Positive Rate:    {metrics.get('positive_rate', 0):.2%}")
    print(f"  Mean Probability: {metrics.get('mean_prob', 0):.4f}")

    if "calibration" in metrics:
        cal = metrics["calibration"]
        print(f"\nCalibration:")
        print(f"  Mean Predicted:   {cal['mean_predicted_prob']:.4f}")
        print(f"  Actual Positive:  {cal['actual_positive_rate']:.4f}")
        print(f"  Bins:             {cal['n_bins']}")

    if "edge_stats" in metrics:
        edge = metrics["edge_stats"]
        print(f"\nEdge vs Market:")
        print(f"  Horses Analyzed:  {edge['n_horses']}")
        print(f"  Mean Edge:        {edge['mean_edge']:+.4f}")
        print(f"  Edge (Winners):   {edge['mean_edge_winners']:+.4f}")
        print(f"  Edge (Losers):    {edge['mean_edge_losers']:+.4f}")
        print(f"  % Positive Edge:  {edge['pct_positive_edge']:.1%}")
        print(f"  Value Bets (>5%): {edge['value_bet_count']}")

    if "roi_top1" in metrics:
        roi = metrics["roi_top1"]
        print(f"\nROI Simulation (Top-1 picks, £{1:.0f} level stakes):")
        print(f"  Bets Placed:      {roi['n_bets']}")
        print(f"  Winners:          {roi['n_wins']}")
        print(f"  Win Rate:         {roi['win_rate']:.1%}")
        print(f"  Avg Odds:         {roi['avg_odds']:.2f}")
        print(f"  Total Staked:     £{roi['total_staked']:.2f}")
        print(f"  Total Return:     £{roi['total_return']:.2f}")
        print(f"  Profit:           £{roi['total_return'] - roi['total_staked']:.2f}")
        print(f"  ROI:              {roi['roi']:+.1%}")
        print(f"  Profit/Bet:       £{roi['profit_per_bet']:+.2f}")

    print("=" * 60)


if __name__ == "__main__":
    # Sanity check with synthetic data
    np.random.seed(42)
    n = 1000
    y_true = np.random.binomial(1, 0.2, n)
    y_prob = np.clip(np.random.beta(2, 5, n) * 0.3 + y_true * 0.4, 0.01, 0.99)

    metrics = evaluate_betting_model(y_true, y_prob)
    print_betting_report(metrics)

