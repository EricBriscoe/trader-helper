"""Black-Scholes price, greeks and implied volatility for European options."""

from math import erf, exp, log, pi, sqrt


def _sign(kind: str) -> int:
    if kind not in ("call", "put"):
        raise ValueError(f"kind must be 'call' or 'put', not {kind!r}")
    return 1 if kind == "call" else -1


def _cdf(x: float) -> float:
    return 0.5 * (1 + erf(x / sqrt(2)))


def _d1(spot, strike, years, vol, rate, div):
    return (log(spot / strike) + (rate - div + vol * vol / 2) * years) / (vol * sqrt(years))


def price(spot: float, strike: float, years: float, vol: float, kind: str = "call",
          rate: float = 0.0, div: float = 0.0) -> float:
    """Option value. `vol`, `rate` and `div` are annual decimals (0.2 = 20%)."""
    sign = _sign(kind)
    forward_leg, strike_leg = spot * exp(-div * years), strike * exp(-rate * years)
    if years <= 0 or vol <= 0:
        return max(0.0, sign * (forward_leg - strike_leg))
    d1 = _d1(spot, strike, years, vol, rate, div)
    d2 = d1 - vol * sqrt(years)
    return sign * (forward_leg * _cdf(sign * d1) - strike_leg * _cdf(sign * d2))


def greeks(spot: float, strike: float, years: float, vol: float, kind: str = "call",
           rate: float = 0.0, div: float = 0.0) -> dict[str, float]:
    """Delta, gamma, vega per vol point, and theta per calendar day."""
    sign = _sign(kind)
    if years <= 0 or vol <= 0:
        return {"delta": float(sign * (spot - strike) > 0) * sign, "gamma": 0.0, "vega": 0.0, "theta": 0.0}
    d1 = _d1(spot, strike, years, vol, rate, div)
    d2 = d1 - vol * sqrt(years)
    pdf = exp(-d1 * d1 / 2) / sqrt(2 * pi)
    carry, discount = exp(-div * years), exp(-rate * years)
    theta = (-spot * carry * pdf * vol / (2 * sqrt(years))
             - sign * rate * strike * discount * _cdf(sign * d2)
             + sign * div * spot * carry * _cdf(sign * d1))
    return {
        "delta": sign * carry * _cdf(sign * d1),
        "gamma": carry * pdf / (spot * vol * sqrt(years)),
        "vega": spot * carry * pdf * sqrt(years) / 100,
        "theta": theta / 365,
    }


def implied_vol(target: float, spot: float, strike: float, years: float, kind: str = "call",
                rate: float = 0.0, div: float = 0.0) -> float:
    """The annual volatility at which `price` equals `target`."""
    low, high = 1e-4, 10.0
    if not price(spot, strike, years, low, kind, rate, div) < target < price(spot, strike, years, high, kind, rate, div):
        raise ValueError(f"no implied volatility: {target} is outside the option's possible values")
    for _ in range(60):
        mid = (low + high) / 2
        if price(spot, strike, years, mid, kind, rate, div) < target:
            low = mid
        else:
            high = mid
    return (low + high) / 2
