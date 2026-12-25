"""Replay an entry and exit rule over saved intraday bars of an option's own price."""

import re
from collections.abc import Sequence
from datetime import date, datetime, time
from typing import Any

from .bars import IntradayBar
from .intraday import entries
from .replay import _summary

_OCC = re.compile(r".+?(\d{6})([CP])(\d{8})")  # root, expiry as YYMMDD, kind, strike in thousandths

Sessions = dict[date, list[IntradayBar]]


def every(contracts: dict[str, Sessions]) -> dict[Any, list[IntradayBar]]:
    """Every session of every contract, named with the contract when there are several."""
    return {f"{day} {symbol}" if len(contracts) > 1 else day: bars
            for symbol, sessions in contracts.items() for day, bars in sessions.items()}


def nearest(contracts: dict[str, Sessions], underlying: Sessions, at: time, kind: str, otm: float = 0.0,
            when: Sequence[str] = ()) -> dict[str, list[IntradayBar]]:
    """One contract per session: the `kind` expiring that day with the strike nearest `otm` percent out of the money.

    Contracts go by OCC symbol, such as 'SPY270115P00095000'. The underlying is priced at the open of its
    first bar at or after `at`, and `when` filters on how it has traded so far, as in `rest_of_session`.
    A session is skipped when the nearest strike on file is more than half the strike spacing from the
    wanted one: a nearer contract may then exist that the files do not hold.
    """
    if kind not in ("call", "put"):
        raise ValueError("choosing contracts by strike needs a kind: 'call' or 'put'")
    listed: dict[date, dict[float, str]] = {}
    for symbol, sessions in contracts.items():
        match = _OCC.fullmatch(symbol)
        if not match:
            raise ValueError(f"{symbol!r} is not an OCC option symbol such as 'SPY270115P00095000'")
        expiry = datetime.strptime(match[1], "%y%m%d").date()
        if match[2] == kind[0].upper() and expiry in sessions:
            listed.setdefault(expiry, {})[int(match[3]) / 1000] = symbol
    picked = {}
    for day, spot, _, matched in entries(underlying, at, when):
        strikes = sorted(listed.get(day, {}))
        if not matched or not strikes:
            continue
        wanted = spot * (1 + (otm if kind == "call" else -otm) / 100)
        strike = min(strikes, key=lambda strike: abs(strike - wanted))
        spacing = min((above - below for below, above in zip(strikes, strikes[1:])), default=0.0)
        if abs(strike - wanted) <= spacing / 2 + 1e-9:
            symbol = listed[day][strike]
            picked[f"{day} {symbol}"] = contracts[symbol][day]
    if not picked:
        raise ValueError(f"no session has a {kind} expiring that day with a strike {otm:g}% out of the money")
    return picked


def exits(sessions: dict[Any, list[IntradayBar]], at: time, take: float | None = None, stop: float | None = None,
          until: time | None = None) -> dict:
    """Buy at the open of the first bar at or after `at`; sell at `take` or `stop` times the entry, or at `until`.

    Without an exit the position is sold at the close of the session's last bar. When one bar spans
    both levels the stop is taken first. A bar that opens beyond a level fills at its open.
    """
    if (take is not None and take <= 1) or (stop is not None and not 0 <= stop < 1):
        raise ValueError("take must be above 1 and stop between 0 and 1: both are multiples of the entry price")
    trades: list[dict[str, Any]] = []
    for day, bars in sessions.items():
        held = [bar for bar in bars if bar.start >= at]
        if not held or held[0].open <= 0:
            continue
        entry, result = held[0].open, None
        for bar in held:
            if until and bar.start >= until:
                result = (bar.open / entry, "time", bar.start)
            elif stop is not None and bar.low <= entry * stop:
                result = (min(bar.open / entry, stop), "stop", bar.start)
            elif take is not None and bar.high >= entry * take:
                result = (max(bar.open / entry, take), "take", bar.start)
            if result:
                break
        multiple, reason, moment = result or (held[-1].close / entry, "last bar", held[-1].start)
        trades.append({"date": str(day), "entry": entry, "multiple": round(multiple, 3), "exit": reason,
                       "exit_bar": f"{moment:%H:%M}"})
    if not trades:
        raise ValueError(f"no session has a bar at or after {at:%H:%M}")
    reasons = [trade["exit"] for trade in trades]
    return {
        "entry_time": f"{at:%H:%M}",
        "multiples": _summary([trade["multiple"] for trade in trades]),
        "exits": {reason: reasons.count(reason) for reason in sorted(set(reasons))},
        "trades": trades,
    }
