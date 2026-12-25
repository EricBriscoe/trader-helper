"""The same tools over MCP (stdio). Needs the optional dependency: pip install 'trader-helper[mcp]'.

`wait` is left out on purpose: a tool call that blocks for hours belongs in a background shell.
"""

from datetime import date, datetime, time
from functools import wraps
from typing import Any, Literal

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from . import bars, blackscholes, chain, exits, intraday, journal, probability, replay, scenario, sessions, sizing

server = MCPServer(
    "trader-helper",
    instructions=(
        "Research and bookkeeping tools for trading. They place no orders and fetch no data: pass in "
        "quotes and files of price bars."),
)


def tool(function):
    """Register a tool whose input errors reach the client with their reason."""
    @wraps(function)
    def run(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except (ValueError, RuntimeError, OSError) as error:
            raise ToolError(str(error)) from error
    return server.tool()(run)


@tool
def option_price(kind: Literal["call", "put"], spot: float, strike: float, days: float, vol_pct: float,
                 rate: float = 0.0, div: float = 0.0) -> dict:
    """Black-Scholes value and greeks. `days` are calendar days to expiry; `vol_pct` is annual, in percent."""
    args: dict[str, Any] = dict(spot=spot, strike=strike, years=days / 365, vol=vol_pct / 100, kind=kind, rate=rate, div=div)
    return {"price": blackscholes.price(**args)} | blackscholes.greeks(**args)


@tool
def implied_vol(kind: Literal["call", "put"], spot: float, strike: float, days: float, price: float,
                rate: float = 0.0, div: float = 0.0) -> dict:
    """Annual implied volatility, in percent, from an option's price."""
    vol = blackscholes.implied_vol(price, spot, strike, days / 365, kind, rate, div)
    return {"implied_vol_pct": vol * 100}


@tool
def market_status(at: str | None = None, through: str | None = None) -> dict:
    """Whether the US regular session is open and when that changes, with holidays and early closes.

    `at` is an ISO datetime (Eastern if no offset); `through` (YYYY-MM-DD) adds the sessions left to that date.
    """
    now = sessions.parse_when(at, datetime.now().astimezone()) if at else datetime.now().astimezone()
    result = sessions.status(now)
    if through:
        result["sessions_through"] = sessions.sessions_until(now, date.fromisoformat(through))
    return result


@tool
def market_state(bars_file: str, vol_bars_file: str | None = None, asof: str | None = None) -> dict:
    """Today's value of every filter replay_position understands (ret3, rv20, dd252, gap, vix ...).

    Call this first, then write `when` filters around the values it returns.
    """
    return replay.market_state(bars.load(bars_file), bars.load(vol_bars_file) if vol_bars_file else [],
                               date.fromisoformat(asof) if asof else None)


@tool
def position_scenario(spot: float, legs: list[str], days: float, moves: list[float] = [-3, -2, -1, 0, 1, 2, 3],
                      after: list[float] = [0]) -> dict:
    """Value of a quoted option position after each percent move in the underlying, before expiry.

    legs: "KIND:STRIKE:PRICE". days: calendar days to expiry. after: calendar days elapsed.
    Values are per share. Each leg keeps the implied volatility of its current quote.
    """
    return scenario.scenario(spot, [replay.Leg.parse(leg, spot) for leg in legs], days, moves, after)


@tool
def replay_position(bars_file: str, spot: float, legs: list[str], days: int, when: list[str] = [],
                    vol_bars_file: str | None = None, pricing: Literal["quote", "vol"] = "quote",
                    vol_now: float | None = None, window: int | None = None, asof: str | None = None) -> dict:
    """Replay a quoted option position over every past day in a similar market state.

    legs: "KIND:STRIKE:PRICE", e.g. ["put:95:1.20"]. days: trading sessions to expiry.
    when: filters such as "ret5<=-2" (5-session return, %), "rv20>=15" (realized vol, %),
    "dd252>=10" (% below the high), "gap<=-1", "vix>=30", "month==6", "dow==0",
    "left==0" (sessions left in the month: 0 on its last).
    Results are payoff divided by premium, so 1.0 breaks even. pricing="vol" reprices each past
    day from the volatility index instead of charging today's premium.
    """
    return replay.replay(
        bars.load(bars_file), [replay.Leg.parse(leg, spot) for leg in legs], days, when=when,
        vol_bars=bars.load(vol_bars_file) if vol_bars_file else [], pricing=pricing, vol_now=vol_now,
        window=window, asof=date.fromisoformat(asof) if asof else None)


@tool
def replay_rest_of_session(bars_file: str, at: str, spot: float | None = None, legs: list[str] = [],
                           when: list[str] = []) -> dict:
    """From a time of day (HH:MM Eastern), how far past sessions moved by the close, and what same-day options paid.

    bars_file holds intraday bars. when: how the session traded before the entry, such as
    "range60<=1" (high-low range of the last 60 minutes, %), "fromopen>=0.5",
    "fromhigh<=0.2", "fromlow<=0.2", "gap<=-1", "dow==4". legs need spot.
    """
    return intraday.rest_of_session(bars.load_intraday(bars_file), time.fromisoformat(at),
                                    [replay.Leg.parse(leg, spot) for leg in legs], when=when)


@tool
def move_probability(spot: float, level: float, days: float, vol_pct: float) -> dict:
    """Chance the underlying finishes beyond `level`, or touches it, within `days` calendar days at `vol_pct` annual volatility."""
    return probability.probability(spot, level, days, vol_pct / 100)


@tool
def option_chain(chain_file: str, kind: Literal["call", "put"], spot: float, expiry: str | None = None,
                 days: float | None = None, delta: float | None = None, max_price: float | None = None,
                 count: int = 5) -> dict:
    """Contracts from a saved option chain nearest a target delta (or the money), with mid, spread, implied vol and delta."""
    return chain.pick(chain.load(chain_file), spot, kind, days, date.fromisoformat(expiry) if expiry else None,
                      delta, max_price, count)


@tool
def replay_exits(bars_file: str, at: str, take: float | None = None, stop: float | None = None,
                 until: str | None = None, underlying_file: str | None = None,
                 kind: Literal["call", "put"] | None = None, otm: float = 0.0, when: list[str] = []) -> dict:
    """Over saved intraday bars of an option's own price: buy at `at` (HH:MM Eastern), sell at `take` or `stop`
    times the entry price, or at `until`. Results are sale price divided by entry price.

    bars_file holds one contract, or a saved response holding several under their OCC symbols. With
    underlying_file (intraday bars of the underlying) each session trades one contract: the `kind` expiring
    that day nearest `otm` percent out of the money, in sessions matching `when` (as in replay_rest_of_session).
    """
    contracts, entry = bars.load_intraday_all(bars_file), time.fromisoformat(at)
    sessions_ = exits.nearest(contracts, bars.load_intraday(underlying_file), entry, kind or "", otm,
                              when) if underlying_file else exits.every(contracts)
    return exits.exits(sessions_, entry, take, stop, time.fromisoformat(until) if until else None)


@tool
def size_position(wealth: float, floor: float, cost: float, multiples: list[float]) -> dict:
    """Contracts that maximise expected log growth of the money above `floor`.

    `cost` is one contract's premium in dollars; `multiples` are equally likely payoff/premium
    outcomes, such as `episode_multiples` from replay_position.
    """
    return sizing.size(wealth, floor, cost, multiples)


@tool
def journal_status(file: str = "journal.jsonl", max_drawdown: float = 0.9) -> dict:
    """Cash, open positions at cost, realized profit, high-water mark, floor and cash still available to risk."""
    return journal.load(file, max_drawdown)


@tool
def journal_record(action: Literal["deposit", "buy", "sell"], file: str = "journal.jsonl", amount: float = 0,
                   symbol: str = "", quantity: float = 0, price: float = 0, multiplier: float = 100,
                   fees: float = 0, note: str = "") -> dict:
    """Append a deposit, or a fill you already got from the broker. This records; it does not trade."""
    return journal.record(file, action, amount=amount, symbol=symbol, quantity=quantity, price=price,
                          multiplier=multiplier, fees=fees, note=note)


@tool
def journal_check(cost: float, file: str = "journal.jsonl", max_drawdown: float = 0.9) -> dict:
    """Whether spending `cost` on premium still leaves the drawdown floor in cash."""
    return journal.check(file, cost, max_drawdown)


def main() -> None:
    server.run()


if __name__ == "__main__":
    main()
