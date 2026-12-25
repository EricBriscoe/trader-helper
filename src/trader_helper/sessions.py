"""US equity and option market sessions: holidays, early closes, next open.

Holidays follow the NYSE's published rules. Past unscheduled closures are listed
below; future ones cannot be known.
"""

from datetime import date, datetime, time, timedelta
from functools import lru_cache
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
OPEN, CLOSE, EARLY_CLOSE = time(9, 30), time(16, 0), time(13, 0)
UNSCHEDULED_CLOSURES = frozenset({
    date(2001, 9, 11), date(2001, 9, 12), date(2001, 9, 13), date(2001, 9, 14),
    date(2004, 6, 11), date(2007, 1, 2), date(2012, 10, 29), date(2012, 10, 30),
    date(2018, 12, 5), date(2025, 1, 9),
})


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    """The nth (or, for n=-1, last) given weekday of a month."""
    if n > 0:
        first = date(year, month, 1)
        return first + timedelta((weekday - first.weekday()) % 7 + 7 * (n - 1))
    last = date(year + month // 12, month % 12 + 1, 1) - timedelta(1)
    return last - timedelta((last.weekday() - weekday) % 7)


def _observed(day: date) -> date:
    return day + timedelta({5: -1, 6: 1}.get(day.weekday(), 0))


def _easter(year: int) -> date:
    a, b, c = year % 19, year // 100, year % 100
    h = (19 * a + b - b // 4 - (b - (b + 8) // 25 + 1) // 3 + 15) % 30
    l = (32 + 2 * (b % 4) + 2 * (c // 4) - h - c % 4) % 7
    m = (a + 11 * h + 22 * l) // 451
    return date(year, (h + l - 7 * m + 114) // 31, (h + l - 7 * m + 114) % 31 + 1)


@lru_cache
def holidays(year: int) -> frozenset[date]:
    fixed = [date(year, 1, 1), date(year, 7, 4), date(year, 12, 25)]
    if year >= 2022:
        fixed.append(date(year, 6, 19))
    return frozenset({
        _nth_weekday(year, 1, 0, 3),      # Martin Luther King Jr. Day
        _nth_weekday(year, 2, 0, 3),      # Presidents' Day
        _easter(year) - timedelta(2),     # Good Friday
        _nth_weekday(year, 5, 0, -1),     # Memorial Day
        _nth_weekday(year, 9, 0, 1),      # Labor Day
        _nth_weekday(year, 11, 3, 4),     # Thanksgiving
        # New Year's Day on a Saturday is not observed: its Friday falls in the prior year's set.
        *(_observed(day) for day in fixed),
    })


def _closes_early(day: date) -> bool:
    eve = (day.month, day.day) in ((7, 3), (12, 24)) and day.weekday() < 4
    return eve or day == _nth_weekday(day.year, 11, 3, 4) + timedelta(1)


def session(day: date) -> tuple[datetime, datetime] | None:
    """Regular-hours open and close for a date, or None when the market is shut."""
    if day.weekday() >= 5 or day in holidays(day.year) or day in UNSCHEDULED_CLOSURES:
        return None
    close = EARLY_CLOSE if _closes_early(day) else CLOSE
    return datetime.combine(day, OPEN, ET), datetime.combine(day, close, ET)


def _sessions_from(day: date):
    while True:
        if hours := session(day):
            yield hours
        day += timedelta(1)


def next_open(now: datetime) -> datetime:
    return next(opens for opens, _ in _sessions_from(now.astimezone(ET).date()) if opens > now)


def next_close(now: datetime) -> datetime:
    return next(closes for _, closes in _sessions_from(now.astimezone(ET).date()) if closes > now)


def status(now: datetime) -> dict:
    """Whether the regular session is open, and when it next changes."""
    now = now.astimezone(ET)
    hours = session(now.date())
    is_open = hours is not None and hours[0] <= now < hours[1]
    change = next_close(now) if is_open else next_open(now)
    result = {
        "now": now.isoformat(timespec="seconds"),
        "open": is_open,
        "closes" if is_open else "opens": change.isoformat(timespec="minutes"),
        "seconds_until_change": int(change.timestamp() - now.timestamp()),  # exact across clock changes
    }
    if change.time() == EARLY_CLOSE or (not is_open and _closes_early(change.date())):
        result["early_close"] = "13:00"
    return result


def sessions_until(now: datetime, last: date) -> int:
    """Trading sessions left through `last`, counting today's if it has not closed."""
    count = 0
    for _, closes in _sessions_from(now.astimezone(ET).date()):
        if closes.date() > last:
            return count
        count += closes > now
    return count


def parse_when(text: str, now: datetime) -> datetime:
    """'open', 'close', 'HH:MM' (Eastern, today) or an ISO datetime (Eastern if no offset)."""
    if text == "open":
        return next_open(now)
    if text == "close":
        return next_close(now)
    if len(text) <= 5:
        return datetime.combine(now.astimezone(ET).date(), time.fromisoformat(text), ET)
    when = datetime.fromisoformat(text)
    return when if when.tzinfo else when.replace(tzinfo=ET)
