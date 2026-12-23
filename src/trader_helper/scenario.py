"""What a quoted option position is worth after a move in the underlying, before expiry.

Use it to decide in advance what to do at each alert level. Each leg keeps the
implied volatility of its current quote, which is the main thing that can be wrong.
"""

from . import blackscholes
from .replay import Leg


def scenario(spot: float, legs: list[Leg], days: float, moves: list[float], after: list[float]) -> dict:
    """Value the position for each percent move in `moves` and each number of days elapsed in `after`.

    `days` are calendar days to expiry. Values are per share: multiply by 100 for one contract.
    """
    if any(elapsed > days for elapsed in after):
        raise ValueError("an 'after' value is later than expiry")
    vols = [blackscholes.implied_vol(leg.price, 1, leg.moneyness, days / 365, leg.kind) for leg in legs]
    cost = sum(leg.price for leg in legs) * spot

    def value(move: float, elapsed: float) -> float:
        return spot * sum(blackscholes.price(1 + move / 100, leg.moneyness, (days - elapsed) / 365, vol, leg.kind)
                          for leg, vol in zip(legs, vols))

    return {
        "cost": round(cost, 4),
        "implied_vol_pct": [round(vol * 100, 1) for vol in vols],
        "assumes": "each leg's implied volatility stays where it is now",
        "grid": [
            {"move_pct": move, "spot": round(spot * (1 + move / 100), 2)} | {
                f"after_{elapsed:g}d": {"value": round(value(move, elapsed), 4),
                                        "multiple": round(value(move, elapsed) / cost, 2)}
                for elapsed in after}
            for move in moves],
    }
