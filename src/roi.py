"""Turn churn probabilities into a profit-maximising targeting decision.

Per targeted customer we pay OFFER_COST. A targeted true churner accepts with
probability ACCEPTANCE_RATE and is then worth SAVED_LTV. Non-churners who get the
offer are pure cost. Untargeted customers cost and save nothing (baseline = $0).

    net_profit(t) = TP(t) * ACCEPTANCE_RATE * SAVED_LTV  -  targeted(t) * OFFER_COST

Break-even precision = OFFER_COST / (ACCEPTANCE_RATE * SAVED_LTV) = 50 / 180 = 27.8%.

The threshold is chosen on out-of-fold TRAIN predictions, then applied unchanged to
TEST, so the test set never influences the decision rule.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import ACCEPTANCE_RATE, OFFER_COST, SAVED_LTV, THRESHOLDS


@dataclass(frozen=True)
class Assumptions:
    offer_cost: float = OFFER_COST
    saved_ltv: float = SAVED_LTV
    acceptance_rate: float = ACCEPTANCE_RATE

    @property
    def break_even_precision(self) -> float:
        return self.offer_cost / (self.acceptance_rate * self.saved_ltv)


def campaign_outcome(y_true, targeted, a: Assumptions = Assumptions()) -> dict:
    """Profit of sending offers to the boolean mask `targeted`."""
    y = np.asarray(y_true).astype(bool)
    t = np.asarray(targeted).astype(bool)
    n_targeted = int(t.sum())
    caught = int((t & y).sum())
    saved_value = caught * a.acceptance_rate * a.saved_ltv
    cost = n_targeted * a.offer_cost
    return {
        "targeted": n_targeted,
        "churners_caught": caught,
        "recall": caught / max(int(y.sum()), 1),
        "precision": caught / n_targeted if n_targeted else 0.0,
        "offer_cost": cost,
        "value_saved": saved_value,
        "net_profit": saved_value - cost,
    }


def threshold_sweep(y_true, proba, thresholds=THRESHOLDS, a: Assumptions = Assumptions()) -> pd.DataFrame:
    proba = np.asarray(proba)
    rows = [{"threshold": t, **campaign_outcome(y_true, proba >= t, a)} for t in thresholds]
    return pd.DataFrame(rows)


def best_threshold(sweep: pd.DataFrame) -> float:
    """Threshold with the highest net profit (ties -> the higher, more conservative one)."""
    top = sweep["net_profit"].max()
    return float(sweep.loc[sweep["net_profit"] == top, "threshold"].max())


def sensitivity(y_train, p_oof, y_test, p_test, offer_costs=(25, 50, 75, 100, 125)) -> pd.DataFrame:
    """How the tuned threshold and its lift over 0.50 change with the offer cost.
    Each threshold is still picked on OOF train predictions and scored on test."""
    rows = []
    for cost in offer_costs:
        a = Assumptions(offer_cost=float(cost))
        t = best_threshold(threshold_sweep(y_train, p_oof, a=a))
        default = campaign_outcome(y_test, np.asarray(p_test) >= 0.50, a)["net_profit"]
        tuned = campaign_outcome(y_test, np.asarray(p_test) >= t, a)["net_profit"]
        rows.append({"offer_cost": cost, "break_even_precision": a.break_even_precision,
                     "roi_threshold": t, "net_default_050": default, "net_roi_optimized": tuned,
                     "gain_usd": tuned - default,
                     "lift_pct": (tuned - default) / abs(default) * 100 if default else np.nan})
    return pd.DataFrame(rows)


def compare_strategies(y_test, p_test, roi_threshold: float, a: Assumptions = Assumptions()) -> pd.DataFrame:
    """No targeting vs default 0.50 vs ROI-optimised threshold (+ blanket reference row)."""
    p = np.asarray(p_test)
    strategies = {
        "No Targeting": np.zeros(len(p), dtype=bool),
        "Default 0.50 Threshold": p >= 0.50,
        f"ROI-Optimized ({roi_threshold:.2f})": p >= roi_threshold,
        "Target Everyone (reference)": np.ones(len(p), dtype=bool),
    }
    df = pd.DataFrame([{"strategy": k, **campaign_outcome(y_test, m, a)} for k, m in strategies.items()])
    default_net = df.loc[1, "net_profit"]
    df["lift_vs_default_pct"] = (df["net_profit"] - default_net) / abs(default_net) * 100 if default_net else np.nan
    return df
