"""Chance that the underlying finishes beyond a level, or touches it before expiry.

Lognormal prices with constant volatility and no drift in the price (zero rates and dividends).
"""

from math import log, sqrt

from .blackscholes import _cdf


def probability(spot: float, level: float, days: float, vol: float) -> dict:
    """`days` are calendar days to expiry; `vol` is annual, as a decimal."""
    if min(spot, level, days, vol) <= 0:
        raise ValueError("spot, level, days and vol must all be above zero")
    spread = vol * sqrt(days / 365)
    distance = abs(log(level / spot)) / spread
    side = 1 if level >= spot else -1          # the log price drifts by -vol^2/2 a year
    finish = _cdf(-distance - side * spread / 2)
    touch = finish + (spot / level) * _cdf(-distance + side * spread / 2)
    return {
        "direction": "above" if side == 1 else "below",
        "finish_beyond_pct": round(finish * 100, 2),
        "touch_pct": round(min(touch, 1.0) * 100, 2),
        "one_sd_move_pct": round(spread * 100, 2),
    }
