"""The `trader` command. Every subcommand prints one JSON object."""

import argparse
import json
import sys
from datetime import date, datetime, time
from functools import partial
from pathlib import Path

from . import bars, blackscholes, chain, exits, intraday, journal, probability, replay, scenario, sessions, sizing, watch


def _option(args) -> dict:
    return dict(spot=args.spot, strike=args.strike, years=args.days / 365, kind=args.kind,
                rate=args.rate, div=args.div)


def _price(args):
    vol = args.vol / 100
    return {"price": round(blackscholes.price(vol=vol, **_option(args)), 4)} | {
        name: round(value, 5) for name, value in blackscholes.greeks(vol=vol, **_option(args)).items()}


def _iv(args):
    return {"implied_vol_pct": round(blackscholes.implied_vol(args.price, **_option(args)) * 100, 2)}


def _market(args):
    now = sessions.parse_when(args.at, datetime.now().astimezone()) if args.at else datetime.now().astimezone()
    result = sessions.status(now)
    if args.through:
        result["sessions_through"] = sessions.sessions_until(now, date.fromisoformat(args.through))
    return result


def _wait(args):
    now = datetime.now().astimezone()
    until = sessions.parse_when(args.until, now) if args.until else None
    get_quote = watch.SOURCES.get(args.source) or (args.quote_cmd and partial(watch.quote, args.quote_cmd))
    return watch.watch(args.when, get_quote, until, args.interval)


def _replay(args):
    result = replay.replay(
        bars.load(args.bars), [replay.Leg.parse(leg, args.spot) for leg in args.leg], args.days,
        when=args.when, vol_bars=bars.load(args.vol_bars) if args.vol_bars else [], pricing=args.pricing,
        vol_now=args.vol_now, window=args.window, asof=date.fromisoformat(args.asof) if args.asof else None)
    if args.save:
        Path(args.save).write_text(json.dumps(result))
    del result["episode_multiples"]
    return result


def _state(args):
    return replay.market_state(bars.load(args.bars), bars.load(args.vol_bars) if args.vol_bars else [],
                               date.fromisoformat(args.asof) if args.asof else None)


def _scenario(args):
    return scenario.scenario(args.spot, [replay.Leg.parse(leg, args.spot) for leg in args.leg], args.days,
                             args.moves, args.after)


def _intraday(args):
    return intraday.rest_of_session(
        bars.load_intraday(args.bars), time.fromisoformat(args.at),
        [replay.Leg.parse(leg, args.spot) for leg in args.leg], when=args.when)


def _prob(args):
    return probability.probability(args.spot, args.level, args.days, args.vol / 100)


def _chain(args):
    return chain.pick(chain.load(args.chain), args.spot, args.kind, args.days,
                      date.fromisoformat(args.expiry) if args.expiry else None, args.delta, args.max_price, args.count)


def _exits(args):
    contracts = {}
    for path in args.bars:
        contracts |= bars.load_intraday_all(path)
    at = time.fromisoformat(args.at)
    sessions_ = exits.nearest(contracts, bars.load_intraday(args.underlying), at, args.kind, args.otm,
                              args.when) if args.underlying else exits.every(contracts)
    return exits.exits(sessions_, at, args.take, args.stop, time.fromisoformat(args.until) if args.until else None)


def _size(args):
    multiples = args.multiples
    if args.replay:
        multiples = json.loads(Path(args.replay).read_text()).get("episode_multiples")
        if multiples is None:
            raise ValueError(f"{args.replay} was not written by `replay --save`")
    return sizing.size(args.wealth, args.floor, args.cost, multiples)


def _journal(args):
    if args.action == "status":
        result = journal.load(args.file, args.max_drawdown)
        result["closed_trades"] = result["closed_trades"][-args.last:] if args.last else []
        return result
    if args.action == "check":
        return journal.check(args.file, args.cost, args.max_drawdown)
    if args.action == "deposit":
        journal.record(args.file, "deposit", amount=args.amount, note=args.note)
    else:
        journal.record(args.file, args.action, symbol=args.symbol, quantity=args.quantity, price=args.price,
                       multiplier=args.multiplier, fees=args.fees, note=args.note)
    return journal.load(args.file, args.max_drawdown) | {"closed_trades": None}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="trader", description=__doc__)
    commands = parser.add_subparsers(required=True)

    def command(name, handler, help):
        sub = commands.add_parser(name, help=help, description=help)
        sub.set_defaults(handler=handler)
        return sub

    for name, handler, help in (("price", _price, "Black-Scholes value and greeks"),
                                ("iv", _iv, "Implied volatility from an option price")):
        sub = command(name, handler, help)
        sub.add_argument("kind", choices=("call", "put"))
        sub.add_argument("--spot", type=float, required=True)
        sub.add_argument("--strike", type=float, required=True)
        sub.add_argument("--days", type=float, required=True, help="calendar days to expiry")
        sub.add_argument("--rate", type=float, default=0.0, help="annual risk-free rate, decimal")
        sub.add_argument("--div", type=float, default=0.0, help="annual dividend yield, decimal")
        if name == "price":
            sub.add_argument("--vol", type=float, required=True, help="annual volatility, percent")
        else:
            sub.add_argument("--price", type=float, required=True)

    sub = command("market", _market, "Is the US market open, and when does that change")
    sub.add_argument("--at", help="a time other than now: HH:MM Eastern or an ISO datetime")
    sub.add_argument("--through", help="also count trading sessions left through this date (YYYY-MM-DD)")

    sub = command("wait", _wait, "Block until a time or a price level, then say which happened")
    sub.add_argument("--until", help="'open', 'close', HH:MM Eastern, or an ISO datetime")
    sub.add_argument("--when", action="append", default=[], metavar="COND", help="e.g. 'SPY<=95'; repeatable")
    feed = sub.add_mutually_exclusive_group()
    feed.add_argument("--source", choices=sorted(watch.SOURCES), help="built-in quote feed (needs its API key)")
    feed.add_argument("--quote-cmd", help="or any shell command printing a price; {symbol} is replaced")
    sub.add_argument("--interval", type=float, default=20, help="seconds between quotes")

    sub = command("replay", _replay, "Replay a quoted option position over similar past days")
    sub.add_argument("--bars", required=True, help="daily bars of the underlying, CSV or JSON")
    sub.add_argument("--spot", type=float, required=True, help="current price of the underlying")
    sub.add_argument("--leg", action="append", required=True, metavar="KIND:STRIKE:PRICE",
                     help="e.g. put:95:1.20; repeatable")
    sub.add_argument("--days", type=int, required=True, help="trading sessions until expiry")
    sub.add_argument("--when", action="append", default=[], metavar="COND",
                     help="market-state filter, e.g. 'ret5<=-2', 'vix>=30', 'rv20>=15'; repeatable")
    sub.add_argument("--vol-bars", help="daily bars of a volatility index, for 'vix' filters and vol pricing")
    sub.add_argument("--pricing", choices=("quote", "vol"), default="quote")
    sub.add_argument("--vol-now", type=float, help="today's volatility index level, if not in --vol-bars")
    sub.add_argument("--window", type=int, help="also report the same calendar window, +/- this many days")
    sub.add_argument("--asof", help="treat this date as today (YYYY-MM-DD)")
    sub.add_argument("--save", help="write the full result, with every episode, to this file for `size`")

    sub = command("state", _state, "Today's value of every filter `replay` understands")
    sub.add_argument("--bars", required=True, help="daily bars of the underlying, CSV or JSON")
    sub.add_argument("--vol-bars", help="daily bars of a volatility index")
    sub.add_argument("--asof", help="treat this date as today (YYYY-MM-DD)")

    sub = command("scenario", _scenario, "What a quoted position is worth after a move, before expiry")
    sub.add_argument("--spot", type=float, required=True)
    sub.add_argument("--leg", action="append", required=True, metavar="KIND:STRIKE:PRICE", help="repeatable")
    sub.add_argument("--days", type=float, required=True, help="calendar days to expiry")
    sub.add_argument("--moves", type=float, nargs="+", default=[-3, -2, -1, 0, 1, 2, 3],
                     help="percent moves in the underlying")
    sub.add_argument("--after", type=float, nargs="+", default=[0], help="calendar days elapsed")

    sub = command("intraday", _intraday, "Replay the rest of the session, for options expiring today")
    sub.add_argument("--bars", required=True, help="intraday bars of the underlying, CSV or JSON")
    sub.add_argument("--at", required=True, help="entry time, HH:MM Eastern")
    sub.add_argument("--spot", type=float, help="current price of the underlying; needed with --leg")
    sub.add_argument("--leg", action="append", default=[], metavar="KIND:STRIKE:PRICE", help="repeatable")
    sub.add_argument("--when", action="append", default=[], metavar="COND",
                     help="how the session has traded so far, e.g. 'range60<=1', 'fromopen>=0.5', "
                          "'fromhigh<=0.2'; repeatable")

    sub = command("prob", _prob, "Chance of finishing beyond a level, or touching it, by expiry")
    sub.add_argument("--spot", type=float, required=True)
    sub.add_argument("--level", type=float, required=True)
    sub.add_argument("--days", type=float, required=True, help="calendar days to expiry")
    sub.add_argument("--vol", type=float, required=True, help="annual volatility, percent")

    sub = command("chain", _chain, "List contracts from a saved option chain near a delta or the money")
    sub.add_argument("kind", choices=("call", "put"))
    sub.add_argument("--chain", required=True, help="saved option chain, CSV or JSON")
    sub.add_argument("--spot", type=float, required=True)
    sub.add_argument("--expiry", help="YYYY-MM-DD, when the file holds several")
    sub.add_argument("--days", type=float, help="calendar days to expiry, if not counted from the expiry date")
    sub.add_argument("--delta", type=float, help="target delta, e.g. 0.25; default is nearest the money")
    sub.add_argument("--max-price", type=float, help="skip contracts asking more than this")
    sub.add_argument("--count", type=int, default=5)

    sub = command("exits", _exits, "Replay a take-profit, stop and time exit over an option's own intraday bars")
    sub.add_argument("--bars", action="append", required=True,
                     help="intraday bars of the option, one contract or a saved response holding several; repeatable")
    sub.add_argument("--at", required=True, help="entry time, HH:MM Eastern")
    sub.add_argument("--take", type=float, help="sell at this multiple of the entry price, e.g. 2")
    sub.add_argument("--stop", type=float, help="sell at this multiple of the entry price, e.g. 0.5")
    sub.add_argument("--until", help="sell at this time if still held, HH:MM Eastern")
    sub.add_argument("--underlying", help="intraday bars of the underlying: trade one contract per session, "
                                          "the --kind expiring that day nearest --otm")
    sub.add_argument("--kind", choices=("call", "put"))
    sub.add_argument("--otm", type=float, default=0, help="percent out of the money at the entry; default 0")
    sub.add_argument("--when", action="append", default=[], metavar="COND",
                     help="how the underlying has traded so far, as in `intraday`; repeatable")

    sub = command("size", _size, "Growth-optimal number of contracts above a floor")
    sub.add_argument("--wealth", type=float, required=True)
    sub.add_argument("--floor", type=float, required=True)
    sub.add_argument("--cost", type=float, required=True, help="premium for one contract, in dollars")
    source = sub.add_mutually_exclusive_group(required=True)
    source.add_argument("--replay", help="file written by `replay --save`")
    source.add_argument("--multiples", type=float, nargs="+", help="equally likely payoff/premium outcomes")

    sub = command("journal", _journal, "Trade journal with a drawdown floor")
    sub.add_argument("--file", default="journal.jsonl")
    sub.add_argument("--max-drawdown", type=float, default=0.9, help="largest tolerated fall from the peak")
    actions = sub.add_subparsers(dest="action", required=True)
    actions.add_parser("status").add_argument("--last", type=int, default=10, help="closed trades to show")
    actions.add_parser("check").add_argument("--cost", type=float, required=True)
    deposit = actions.add_parser("deposit")
    deposit.add_argument("amount", type=float)
    deposit.add_argument("--note", default="")
    for action in ("buy", "sell"):
        trade = actions.add_parser(action)
        trade.add_argument("symbol", help="any label, e.g. 'SPY 2027-01-15 95P'")
        trade.add_argument("quantity", type=float)
        trade.add_argument("price", type=float)
        trade.add_argument("--multiplier", type=float, default=100, help="100 for options, 1 for shares")
        trade.add_argument("--fees", type=float, default=0)
        trade.add_argument("--note", default="")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        result = args.handler(args)
    except (ValueError, RuntimeError, OSError) as error:
        print(json.dumps({"error": str(error)}))
        return 1
    print(json.dumps({key: value for key, value in result.items() if value is not None}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
