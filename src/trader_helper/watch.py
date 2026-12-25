"""Block until a time arrives or a price crosses a level, so an agent can idle instead of polling.

Quotes come from a named source or from any shell command you supply. The command
gets the symbol as {symbol} and must print the price.
"""

import json
import os
import re
import shlex
import subprocess
import time
from collections.abc import Sequence
from datetime import datetime
from urllib.parse import urlencode
from urllib.request import urlopen

from .sessions import ET

_CONDITION = re.compile(r"(.+?)(<=|>=)(-?\d+(?:\.\d+)?)")
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


def parse_condition(text: str) -> tuple[str, str, float]:
    match = _CONDITION.fullmatch(text.replace(" ", ""))
    if not match:
        raise ValueError(f"cannot read condition {text!r}; expected 'SPY<=95' or 'SPY>=105'")
    symbol, op, level = match.groups()
    return symbol, op, float(level)


def quote(command: str, symbol: str) -> float:
    """Run the quote command for one symbol and return the last number it prints."""
    done = subprocess.run(command.replace("{symbol}", shlex.quote(symbol)), shell=True, capture_output=True,
                          text=True, timeout=30)
    numbers = _NUMBER.findall(done.stdout.replace(",", ""))
    if done.returncode or not numbers:
        raise RuntimeError(f"quote command failed for {symbol}: {(done.stderr or done.stdout).strip()[:200]}")
    return float(numbers[-1])


def alphavantage(symbol: str) -> float:
    """Latest price from Alpha Vantage. Free keys are rate limited and may be delayed."""
    key = os.environ.get("ALPHAVANTAGE_API_KEY")
    if not key:
        raise ValueError("set ALPHAVANTAGE_API_KEY to use the alphavantage source")
    query = urlencode({"function": "GLOBAL_QUOTE", "symbol": symbol, "apikey": key})
    with urlopen(f"https://www.alphavantage.co/query?{query}", timeout=30) as response:
        reply = json.load(response)
    try:
        return float(reply["Global Quote"]["05. price"])
    except (KeyError, TypeError, ValueError):
        raise RuntimeError(f"Alpha Vantage gave no quote for {symbol}: {str(reply)[:200]}") from None


SOURCES = {"alphavantage": alphavantage}


def watch(conditions: Sequence[str] = (), get_quote=None, until: datetime | None = None,
          interval: float = 20, sleep=time.sleep) -> dict:
    """Return when any condition is met or `until` passes, saying which.

    `get_quote` takes a symbol and returns its price: one of SOURCES, or `quote` bound to a command.
    """
    parsed = [(text, *parse_condition(text)) for text in conditions]
    if parsed and not get_quote:
        raise ValueError("price conditions need a quote source or a quote command")
    if not parsed and not until:
        raise ValueError("nothing to wait for: give a condition or a time")
    failures = 0
    while True:
        now = datetime.now(ET)
        quotes = {}
        try:
            quotes = {symbol: get_quote(symbol) for symbol in {symbol for _, symbol, _, _ in parsed}}
            failures = 0
        except (RuntimeError, OSError, subprocess.TimeoutExpired) as error:
            failures += 1
            if failures == 5:
                raise RuntimeError(f"5 quote failures in a row; last: {error}") from error
        for text, symbol, op, level in parsed:
            if symbol in quotes and (quotes[symbol] <= level if op == "<=" else quotes[symbol] >= level):
                return {"fired": text, "at": now.isoformat(timespec="seconds"), "quotes": quotes}
        if until and now >= until:
            return {"fired": "time", "at": now.isoformat(timespec="seconds"), "quotes": quotes}
        remaining = until.timestamp() - now.timestamp() if until else interval  # exact across clock changes
        sleep(min(interval, remaining) if parsed else remaining)
