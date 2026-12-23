"""Replay an entry and exit rule over saved intraday bars of an option's own price."""

from datetime import date, time

from .bars import IntradayBar
from .replay import _summary


def exits(sessions: dict[date, list[IntradayBar]], at: time, take: float | None = None, stop: float | None = None,
          until: time | None = None) -> dict:
    """Buy at the open of the first bar at or after `at`; sell at `take` or `stop` times the entry, or at `until`.

    Without an exit the position is sold at the close of the session's last bar. When one bar spans
    both levels the stop is taken first. A bar that opens beyond a level fills at its open.
    """
    if (take is not None and take <= 1) or (stop is not None and not 0 <= stop < 1):
        raise ValueError("take must be above 1 and stop between 0 and 1: both are multiples of the entry price")
    trades = []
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
