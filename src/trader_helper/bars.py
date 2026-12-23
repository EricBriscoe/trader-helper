"""Load daily or intraday price bars from CSV or JSON, whatever the provider called the columns."""

import csv
import json
import re
from dataclasses import dataclass
from datetime import UTC, date, datetime, time
from math import log, sqrt
from pathlib import Path
from statistics import stdev

from .sessions import ET, session

_ALIASES = {
    "date": ("date", "begins_at", "observation_date", "timestamp", "datetime", "time", "t"),
    "open": ("open", "open_price", "o"),
    "high": ("high", "high_price", "h"),
    "low": ("low", "low_price", "l"),
    "close": ("close", "close_price", "adj close", "c"),
}


@dataclass(frozen=True, slots=True)
class Bar:
    date: date
    open: float
    high: float
    low: float
    close: float


@dataclass(frozen=True, slots=True)
class IntradayBar:
    start: time  # Eastern time
    open: float
    high: float
    low: float
    close: float


def _normalise(row: dict) -> dict:
    """Lower-case the column names and drop numbering such as Alpha Vantage's '4. close'."""
    return {re.sub(r"^\d+\.\s*", "", key.strip().lower()): value for key, value in row.items() if key}


def _pick(row: dict, field: str):
    return next((row[name] for name in _ALIASES[field] if row.get(name) not in (None, "")), None)


def _find_rows(node):
    """The first list of bar-like objects anywhere inside a JSON document."""
    is_bar = lambda item: isinstance(item, dict) and isinstance(_pick(_normalise(item), "close"), (str, int, float))
    if isinstance(node, list):
        if node and is_bar(node[0]):
            return node
        children = node
    elif isinstance(node, dict):
        if node and all(map(is_bar, node.values())):  # bars keyed by timestamp
            return [{"date": stamp} | bar for stamp, bar in node.items()]
        children = node.values()
    else:
        return None
    return next((rows for rows in map(_find_rows, children) if rows), None)


def _moment(value) -> datetime:
    """A timestamp as a datetime: epoch seconds or milliseconds, or ISO text such as 2027-01-15 or 20270115."""
    if isinstance(value, (int, float)) or (str(value).isdigit() and len(str(value)) != 8):
        seconds = float(value)
        return datetime.fromtimestamp(seconds / 1000 if seconds > 1e11 else seconds, UTC)
    return datetime.fromisoformat(str(value).strip())


def _rows(path: str | Path):
    """Each bar in the file as (timestamp value, open, high, low, close)."""
    text = Path(path).read_text()
    if text.lstrip()[:1] in ("[", "{"):
        rows = _find_rows(json.loads(text))
        if not rows:
            raise ValueError(f"{path}: no list of bars with a close price found")
    else:
        rows = csv.DictReader(text.splitlines())
    for raw in rows:
        row = _normalise(raw)
        if len(row) == 2:  # a date and one value, as in a FRED series download
            row["close"] = list(row.values())[1]
        if _pick(row, "close") in (None, "."):  # a day with no observation
            continue
        close = float(_pick(row, "close"))
        yield _pick(row, "date"), *(float(_pick(row, field) or close) for field in ("open", "high", "low")), close


def load(path: str | Path) -> list[Bar]:
    """Daily bars in date order. Raises if the file holds more than one bar per date."""
    bars = {}
    for stamp, *prices in _rows(path):
        day = _moment(stamp).date()
        if day in bars:
            raise ValueError(f"{path}: more than one bar on {day}; use load_intraday for intraday bars")
        bars[day] = Bar(day, *prices)
    if not bars:
        raise ValueError(f"{path}: no bars found")
    return [bars[day] for day in sorted(bars)]


def load_intraday(path: str | Path) -> dict[date, list[IntradayBar]]:
    """Regular-hours intraday bars grouped by session, in time order.

    Timestamps are bar start times. Those without a UTC offset are read as Eastern.
    Bars outside the day's regular session are dropped.
    """
    sessions: dict[date, list[IntradayBar]] = {}
    for stamp, *prices in _rows(path):
        moment = _moment(stamp)
        moment = moment.astimezone(ET) if moment.tzinfo else moment
        hours = session(moment.date())  # None on holidays; ends at 13:00 on half days
        if hours and hours[0].time() <= moment.time() < hours[1].time():
            sessions.setdefault(moment.date(), []).append(IntradayBar(moment.time(), *prices))
    if not sessions:
        raise ValueError(f"{path}: no regular-hours bars found")
    return {day: sorted(sessions[day], key=lambda bar: bar.start) for day in sorted(sessions)}


def realized_vol(closes: list[float], end: int, days: int) -> float | None:
    """Annualised volatility, in percent, of the `days` daily log returns ending at index `end`."""
    if end < days or days < 2:
        return None
    returns = [log(closes[i] / closes[i - 1]) for i in range(end - days + 1, end + 1)]
    return stdev(returns) * sqrt(252) * 100
