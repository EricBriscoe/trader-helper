"""Replay the rest of the trading day, for options that expire at today's close.

The question it answers: "from this time of day, in sessions that had traded like
today so far, how far did the price go by the close, and what did an option at
this strike distance and price pay?" Each session counts once.
"""

from collections.abc import Iterator, Sequence
from datetime import date, datetime, time, timedelta
from statistics import mean, pstdev, quantiles
from typing import Any

from . import sessions as market
from .bars import IntradayBar
from .replay import Leg, _mean_interval, _parse_conditions, _summary


def _feature(name: str, minutes: int, entry: float, at: time, before: list[IntradayBar], day: date,
             day_open: float, prior_close: float | None):
    """One measure of how the session has traded up to the entry, or None if it cannot be known yet."""
    if name == "fromopen":   # percent from the session's open to the entry
        return (entry / day_open - 1) * 100
    if name == "gap":        # percent from the prior session's close to this open
        return (day_open / prior_close - 1) * 100 if prior_close else None
    if name == "month":
        return day.month
    if name == "dow":        # Monday is 0
        return day.weekday()
    if not before:
        return None
    if name == "fromhigh":   # percent below the session high so far
        return (1 - entry / max(bar.high for bar in before)) * 100
    if name == "fromlow":    # percent above the session low so far
        return (entry / min(bar.low for bar in before) - 1) * 100
    if name == "range":      # high-to-low range of the last `minutes`, as a percent of the entry price
        since = (datetime.combine(day, at) - timedelta(minutes=minutes)).time()
        recent = [bar for bar in before if bar.start >= since]
        return (max(bar.high for bar in recent) - min(bar.low for bar in recent)) / entry * 100 if recent else None
    raise ValueError(f"unknown feature {name!r}; use fromopen, fromhigh, fromlow, range<MINUTES>, gap, month or dow")


def _moves(moves: list[float]) -> dict:
    if len(moves) < 2:
        return {"n": len(moves)}
    deciles = quantiles(moves, n=10)
    return {
        "n": len(moves),
        "mean": round(mean(moves), 3),
        "sd": round(pstdev(moves), 3),
        "mean_abs": round(mean(map(abs, moves)), 3),
        "p10": round(deciles[0], 3),
        "p50": round(deciles[4], 3),
        "p90": round(deciles[8], 3),
    }


def _complete(day: date, bars: list[IntradayBar]) -> bool:
    """Whether the bars run to the session's close, so a day still in progress is never scored."""
    hours = market.session(day)
    if not hours or len(bars) < 2:
        return False
    starts = [datetime.combine(day, bar.start) for bar in bars]
    width = min(later - earlier for earlier, later in zip(starts, starts[1:]))  # survives a missing bar
    return (datetime.combine(day, bars[-1].start) + width).time() >= hours[1].time()


def entries(sessions: dict[date, list[IntradayBar]], at: time,
            when: Sequence[str] = ()) -> Iterator[tuple[date, float, float, bool]]:
    """Each complete session with a bar at or after `at`: its date, the open of that bar, the close, and whether it matches `when`."""
    conditions = _parse_conditions(list(when), {"range": 90})
    prior_close = None
    for day, bars in sessions.items():
        after = [bar for bar in bars if bar.start >= at]
        if after and _complete(day, bars):
            entry = after[0].open
            before = bars[:len(bars) - len(after)]
            values = ((_feature(name, n, entry, at, before, day, bars[0].open, prior_close), compare, level)
                      for name, n, compare, level in conditions)
            yield day, entry, bars[-1].close, all(
                value is not None and compare(value, level) for value, compare, level in values)
        prior_close = bars[-1].close


def rest_of_session(sessions: dict[date, list[IntradayBar]], at: time, legs: Sequence[Leg] = (),
                    when: Sequence[str] = ()) -> dict:
    """Enter at `at` in every past session matching `when` and hold to that session's close.

    The entry price is the open of the first bar starting at or after `at`. Legs are charged
    today's premium as a share of the price, so compare `move_pct.mean_abs` against what
    the options cost on the day you are looking at, not only the payoff multiples.
    """
    cost = sum(leg.price for leg in legs)
    rows = []  # (day, percent move to the close, payoff multiple, matches the filter)
    for day, entry, close, matched in entries(sessions, at, when):
        move = close / entry
        multiple = sum(max(0.0, (move - leg.moneyness) * (1 if leg.kind == "call" else -1))
                       for leg in legs) / cost if legs else 0.0
        rows.append((day, (move - 1) * 100, multiple, matched))
    if not rows:
        raise ValueError(f"no complete session has a bar at or after {at:%H:%M}")
    matching = [row for row in rows if row[3]]

    out: dict[str, Any] = {
        "entry_time": f"{at:%H:%M}",
        "history": f"{rows[0][0]} to {rows[-1][0]}",
        "move_to_close_pct": {"matching_sessions": _moves([row[1] for row in matching]),
                              "all_sessions": _moves([row[1] for row in rows])},
    }
    if legs:
        multiples = [row[2] for row in matching]
        out["payoff_multiple"] = {
            "matching_sessions": _summary(multiples) | {"mean_90pct_interval": _mean_interval(multiples)},
            "all_sessions": _summary([row[2] for row in rows]),
        }
        out["premium_pct_of_spot"] = round(cost * 100, 3)
    out["latest_matching"] = [
        {"date": day.isoformat(), "move_pct": round(move, 2)} | ({"multiple": round(multiple, 2)} if legs else {})
        for day, move, multiple, _ in matching[-5:]]
    warnings = []
    if len(matching) < 30:
        warnings.append(f"Only {len(matching)} matching sessions: treat this as a rough prior, not an edge.")
    if legs:
        warnings.append(
            "Legs are charged today's premium in every past session. Same-day option prices move with the "
            "market's state, so a multiple above 1 here is not an edge until real option prices for those "
            "sessions agree.")
    out["warnings"] = warnings
    return out
