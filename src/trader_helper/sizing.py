"""How many contracts to buy: maximise expected log growth of the money above a floor."""

from math import log
from statistics import mean
from typing import Any


def size(wealth: float, floor: float, cost: float, multiples: list[float]) -> dict:
    """Best whole number of contracts for a long-premium bet.

    `cost` is the premium for one contract in dollars. `multiples` are equally
    likely outcomes, each the payoff divided by the premium (0 = expires worthless).
    Money at or below `floor` is treated as untouchable.
    """
    surplus = wealth - floor
    if surplus <= 0 or cost <= 0 or not multiples:
        raise ValueError("need wealth above the floor, a positive cost and at least one outcome")
    table: list[dict[str, Any]] = []
    contracts = 0
    # Premium never exceeds the surplus: the sample's worst outcome is not the worst possible one.
    while contracts * cost <= surplus and all(surplus + contracts * cost * (m - 1) > 0 for m in multiples):
        growth = mean(log((surplus + contracts * cost * (m - 1)) / surplus) for m in multiples)
        table.append({
            "contracts": contracts,
            "expected_log_growth": round(growth, 5),
            "share_of_surplus_at_risk": round(contracts * cost / surplus, 3),
        })
        contracts += 1
    best = max(table, key=lambda row: row["expected_log_growth"])
    return {
        "contracts": best["contracts"],
        "expected_log_growth": best["expected_log_growth"],
        "mean_multiple": round(mean(multiples), 3),
        "surplus_above_floor": round(surplus, 2),
        "table": table[:best["contracts"] + 3],
    }
