"""Replay a quoted option position over every past day that looked like today.

The question it answers: "on past days in this market state, what did an option
at this strike distance and price pay if held to expiry?" It reports overlapping
days and independent episodes separately, a no-filter baseline, and the same
calendar window in every year.
"""

import random
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from math import sqrt
from statistics import mean, median
from typing import Any

from . import blackscholes
from .bars import Bar, realized_vol
from .sessions import ET, sessions_until

_CONDITION = re.compile(r"([a-z]+?)(\d*)(<=|>=|==|<|>)(-?\d+(?:\.\d+)?)")
_COMPARE = {
    "<=": lambda a, b: a <= b, ">=": lambda a, b: a >= b, "==": lambda a, b: a == b,
    "<": lambda a, b: a < b, ">": lambda a, b: a > b,
}


@dataclass(frozen=True)
class Leg:
    kind: str
    moneyness: float  # strike / spot
    price: float      # premium / spot

    @classmethod
    def parse(cls, text: str, spot: float | None) -> "Leg":
        """'put:95:1.20' is a 95 put quoted at 1.20."""
        if not spot or spot <= 0:
            raise ValueError("a leg needs the current price of the underlying (spot)")
        kind, strike, price = text.split(":")
        if kind not in ("call", "put"):
            raise ValueError(f"leg kind must be 'call' or 'put', not {kind!r}")
        if float(strike) <= 0 or float(price) <= 0:
            raise ValueError(f"leg {text!r} needs a strike and a price above zero")
        return cls(kind, float(strike) / spot, float(price) / spot)


def _feature(name: str, days: int, i: int, bars: list[Bar], closes: list[float], vol: dict[date, float]):
    """One market-state measure on day i, or None when there is not enough history."""
    if name == "ret":      # percent change over the last `days` sessions
        return (closes[i] / closes[i - days] - 1) * 100 if i >= days else None
    if name == "rv":       # annualised realized volatility, percent
        return realized_vol(closes, i, days)
    if name == "dd":       # percent below the highest close of the last `days` sessions
        return (1 - closes[i] / max(closes[i - days:i + 1])) * 100 if i >= days else None
    if name == "gap":      # percent from the prior close to this open
        return (bars[i].open / closes[i - 1] - 1) * 100 if i else None
    if name == "vix":      # close of the volatility index
        return vol.get(bars[i].date)
    if name == "month":
        return bars[i].date.month
    if name == "dow":      # Monday is 0
        return bars[i].date.weekday()
    if name == "left":     # sessions left in the month after this one, by the exchange calendar
        day = bars[i].date
        month_end = date(day.year + day.month // 12, day.month % 12 + 1, 1) - timedelta(1)
        return sessions_until(datetime.combine(day, time.max, ET), month_end)
    raise ValueError(f"unknown feature {name!r}; use ret<N>, rv<N>, dd<N>, gap, vix, month, dow or left")


def _parse_conditions(when: list[str], defaults: dict[str, int] = {"ret": 1, "rv": 20, "dd": 252}):
    parsed = []
    for text in when:
        match = _CONDITION.fullmatch(text.replace(" ", ""))
        if not match:
            raise ValueError(f"cannot read condition {text!r}; expected something like 'ret5<=-2' or 'vix>=30'")
        name, days, op, level = match.groups()
        parsed.append((name, int(days or defaults.get(name, 0)), _COMPARE[op], float(level)))
    return parsed


def _through(bars: list[Bar], asof: date | None) -> list[Bar]:
    """The bars up to the as-of date: nothing after it may be used."""
    kept = [bar for bar in bars if not asof or bar.date <= asof]
    if not kept:
        raise ValueError(f"no bars on or before {asof}")
    return kept


def market_state(bars: list[Bar], vol_bars: Sequence[Bar] = (), asof: date | None = None) -> dict:
    """Today's value of every feature `replay` can filter on, so filters describe the real present."""
    bars = _through(bars, asof)
    asof = bars[-1].date
    closes = [bar.close for bar in bars]
    vol = {bar.date: bar.close for bar in vol_bars}
    i = len(bars) - 1
    names = [("ret", 1), ("ret", 3), ("ret", 5), ("ret", 10), ("rv", 10), ("rv", 20), ("dd", 252), ("gap", 0),
             ("vix", 0), ("left", 0)]
    state: dict[str, Any] = {"asof": bars[i].date.isoformat(), "close": closes[i]}
    for name, days in names:
        value = _feature(name, days, i, bars, closes, vol)
        if value is not None:
            state[f"{name}{days or ''}"] = round(value, 2)
    # One-day moves the two volatility measures correspond to, in percent.
    for key, label in (("rv20", "realized_daily_move"), ("vix", "index_implied_daily_move")):
        if key in state:
            state[label] = round(state[key] / sqrt(252), 2)
    return state


def _summary(multiples: list[float]) -> dict:
    if not multiples:
        return {"n": 0}
    share = lambda level: round(sum(m >= level for m in multiples) / len(multiples), 3)
    return {
        "n": len(multiples),
        "mean": round(mean(multiples), 3),
        "median": round(median(multiples), 3),
        "paid_more_than_cost": round(sum(m > 1 for m in multiples) / len(multiples), 3),
        "paid_2x": share(2),
        "paid_5x": share(5),
    }


def _independent(indices: list[int], days: int) -> list[int]:
    """Drop entries that start before the previous kept trade has expired."""
    kept: list[int] = []
    for i in indices:
        if not kept or i - kept[-1] >= days:
            kept.append(i)
    return kept


def _mean_interval(multiples: list[float]) -> list[float] | None:
    """90% bootstrap interval for the mean."""
    if len(multiples) < 2:
        return None
    rng = random.Random(0)
    means = sorted(mean(rng.choices(multiples, k=len(multiples))) for _ in range(2000))
    return [round(means[100], 3), round(means[1899], 3)]


def replay(bars: list[Bar], legs: list[Leg], days: int, when: Sequence[str] = (), vol_bars: Sequence[Bar] = (),
           pricing: str = "quote", vol_now: float | None = None, window: int | None = None,
           asof: date | None = None) -> dict:
    """Hold `legs` for `days` sessions from every past close matching `when`.

    pricing="quote" charges today's premium (as a share of spot) on every past day.
    pricing="vol" reprices each leg on each past day from that day's volatility
    index, keeping today's ratio of the leg's implied volatility to the index.
    """
    if days < 1:
        raise ValueError("days must be at least 1")
    bars = _through(bars, asof)
    asof = asof or bars[-1].date
    closes = [bar.close for bar in bars]
    vol = {bar.date: bar.close for bar in vol_bars}
    conditions = _parse_conditions(list(when))
    years = days / 252

    if pricing == "vol":
        vol_now = vol_now or vol.get(asof)
        if not vol_now:
            raise ValueError("pricing='vol' needs volatility-index bars covering the as-of date, or vol_now")
        ratios = [blackscholes.implied_vol(leg.price, 1, leg.moneyness, years, leg.kind) / vol_now for leg in legs]
    elif pricing != "quote":
        raise ValueError("pricing must be 'quote' or 'vol'")

    def multiple(i: int) -> float | None:
        move = closes[i + days] / closes[i]
        payoff = sum(max(0.0, (move - leg.moneyness) * (1 if leg.kind == "call" else -1)) for leg in legs)
        if pricing == "quote":
            return payoff / sum(leg.price for leg in legs)
        if bars[i].date not in vol:
            return None
        cost = sum(blackscholes.price(1, leg.moneyness, years, ratio * vol[bars[i].date], leg.kind)
                   for leg, ratio in zip(legs, ratios))
        return payoff / cost

    results = {i: m for i in range(len(bars) - days) if (m := multiple(i)) is not None}

    def matches(i: int) -> bool:
        values = (( _feature(name, n, i, bars, closes, vol), compare, level) for name, n, compare, level in conditions)
        return all(value is not None and compare(value, level) for value, compare, level in values)

    matched = [i for i in results if matches(i)]
    episodes = _independent(matched, days)
    episode_multiples = [results[i] for i in episodes]

    out: dict[str, Any] = {
        "asof": asof.isoformat(),
        "history": f"{bars[0].date} to {bars[-1].date}",
        "hold_sessions": days,
        "pricing": pricing,
        "matching_days": _summary([results[i] for i in matched]),
        "independent_episodes": _summary(episode_multiples) | {"mean_90pct_interval": _mean_interval(episode_multiples)},
        "all_days_baseline": _summary([results[i] for i in _independent(list(results), days)]),
    }

    if episodes:
        years_seen = sorted({bars[i].date.year for i in results})
        thirds = [years_seen[len(years_seen) * k // 3] for k in (1, 2)]
        periods: dict[str, list[float]] = {}
        for i in episodes:
            year = bars[i].date.year
            label = "early" if year < thirds[0] else "middle" if year < thirds[1] else "late"
            periods.setdefault(label, []).append(results[i])
        out["by_period"] = {
            label: {"n": len(ms), "mean": round(mean(ms), 3)} for label, ms in periods.items()
        } | {"period_starts": {"middle": thirds[0], "late": thirds[1]}}
        out["latest_episodes"] = [
            {"date": bars[i].date.isoformat(), "multiple": round(results[i], 2)} for i in episodes[-5:]
        ]

    if window is not None:
        by_year: dict[int, list[float]] = {}
        for i in results:
            day = bars[i].date
            for year in (day.year - 1, day.year, day.year + 1):  # the window may straddle New Year
                anchor = date(year, asof.month, min(asof.day, 28) if asof.month == 2 else asof.day)
                if abs((day - anchor).days) <= window:
                    by_year.setdefault(year, []).append(results[i])
        yearly = [mean(ms) for ms in by_year.values()]
        out["same_calendar_window"] = _summary(yearly) | {"unit": "one average per year", "window_days": window}

    warnings = []
    if len(episodes) < 30:
        warnings.append(f"Only {len(episodes)} independent episodes: treat the mean as a rough prior, not an edge.")
    if pricing == "quote" and conditions:
        warnings.append(
            "Quote pricing charges today's premium on every past day. If the filter picks days more "
            "volatile than today, real options cost more then and this overstates the payoff. "
            "Compare with pricing='vol'.")
    if out["all_days_baseline"].get("mean", 0) > 1.15:
        warnings.append("The no-filter baseline is above 1.15x, which usually means the premium entered is too low "
                        "for this history, or the sample trended one way.")
    out["warnings"] = warnings
    out["episode_multiples"] = [round(m, 4) for m in episode_multiples]
    return out
