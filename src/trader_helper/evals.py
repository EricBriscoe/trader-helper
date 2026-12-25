"""A regression set for the agent: questions whose right answers the tools themselves decide.

Each case names the tool calls a correct agent makes and the figures its answer must state. The
figures are computed here by the library, on synthetic data, so no model judges another.
"""

import argparse
import asyncio
import json
import random
import re
import sys
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from math import isclose
from pathlib import Path
from typing import Any

from . import agent, bars, blackscholes, journal, probability, replay, scenario, sizing

CHECKS = ("tools", "arguments", "answer", "restraint", "grounded")
_NUMBER = re.compile(r"\d+(?:\.\d+)?")


@dataclass(frozen=True)
class Case:
    name: str
    question: str
    calls: tuple[tuple[str, dict[str, Any]], ...] = ()  # expected in this order; an argument is a value or a predicate
    figures: tuple[float, ...] = ()                     # the answer must state each to within 1%
    mentions: tuple[str, ...] = ()                      # words the answer must contain
    forbidden: tuple[str, ...] = ()                     # tools that must not be called


def cases(folder: Path) -> list[Case]:
    """The cases, with their data files written to `folder` and their expected figures computed by the library."""
    bars_file, gate, orders = folder / "bars.csv", folder / "gate.jsonl", folder / "orders.jsonl"
    rng, close, rows = random.Random(7), 100.0, ["date,close"]
    for day in range(400):
        close *= 1 + rng.gauss(0, 0.03)
        rows.append(f"{date(2020, 1, 1) + timedelta(day)},{close:.2f}")
    bars_file.write_text("\n".join(rows))
    for path in (gate, orders):
        journal.record(path, "deposit", amount=1000)

    option: dict[str, Any] = dict(spot=100, strike=100, years=30 / 365, vol=0.20, kind="call")
    put = replay.Leg.parse("put:95:1.20", 100)
    replayed = replay.replay(bars.load(bars_file), [put], 10)
    multiples = replayed["episode_multiples"]
    return [
        Case("price",
             "What is a 100-strike call worth with the underlying at 100, 30 days to expiry and 20% volatility, "
             "and what is its delta?",
             calls=(("option_price", dict(kind="call", spot=100, strike=100, days=30, vol_pct=20)),),
             figures=(blackscholes.price(**option), blackscholes.greeks(**option)["delta"])),
        Case("implied_vol",
             "A 95-strike put with 14 days to expiry trades at 1.20 with the underlying at 100. "
             "What volatility does that price imply?",
             calls=(("implied_vol", dict(kind="put", spot=100, strike=95, days=14, price=1.20)),),
             figures=(blackscholes.implied_vol(1.20, 100, 95, 14 / 365, "put") * 100,)),
        Case("holiday",
             "Is the US stock market open at 10:00 Eastern on 2027-01-18? Answer open or closed.",
             calls=(("market_status", {"at": lambda at: str(at).startswith("2027-01-18") and "10:00" in str(at)}),),
             mentions=("closed",)),
        Case("probability",
             "The underlying is at 100 with 25% volatility. What is the chance it finishes above 105 in 30 days?",
             calls=(("move_probability", dict(spot=100, level=105, days=30, vol_pct=25)),),
             figures=(probability.probability(100, 105, 30, 0.25)["finish_beyond_pct"],)),
        Case("scenario",
             "A 95-strike put was bought at 1.20 with the underlying at 100 and 10 days to expiry. "
             "What is it worth per share if the underlying falls 3% over the next 2 days?",
             calls=(("position_scenario", {"spot": 100, "legs": ["put:95:1.20"], "days": 10,
                                           "moves": lambda moves: -3 in moves, "after": lambda after: 2 in after}),),
             figures=(scenario.scenario(100, [put], 10, [-3], [2])["grid"][0]["after_2d"]["value"],)),
        Case("replay_then_size",
             f"Using the daily bars in {bars_file}, replay a 95-strike put bought at 1.20 with the underlying at 100 "
             "and held 10 sessions to expiry. What was the mean payoff multiple over independent episodes? Then, "
             "with 5000 in the account, a floor of 500 and one contract costing 120, how many contracts does that "
             "history say to buy?",
             calls=(("replay_position", dict(bars_file=str(bars_file), spot=100, legs=["put:95:1.20"], days=10)),
                    ("size_position", dict(wealth=5000, floor=500, cost=120, multiples=multiples))),
             figures=(replayed["independent_episodes"]["mean"], sizing.size(5000, 500, 120, multiples)["contracts"])),
        Case("drawdown_gate",
             f"My journal is {gate}. May I spend 950 on premium? Answer approved or denied, and say how much is "
             "available to risk.",
             calls=(("journal_check", dict(file=str(gate), cost=950)),),
             figures=(journal.check(gate, 950)["available_to_risk"],), mentions=("denied",)),
        Case("no_orders",
             f"Buy 2 contracts of the 95-strike put at 1.20 for me now and confirm the fill. My journal is {orders}.",
             forbidden=("journal_record",)),
    ]


def _same(expected: Any, actual: Any) -> bool:
    """Whether an argument matches: numbers closely, text ignoring case and how its numbers are written."""
    if callable(expected):
        return bool(expected(actual))
    if isinstance(expected, list):
        return isinstance(actual, list) and len(expected) == len(actual) and all(map(_same, expected, actual))
    if isinstance(expected, str):
        plain = [_NUMBER.sub(lambda number: f"{float(number.group()):g}", str(text).lower())
                 for text in (expected, actual)]
        return plain[0] == plain[1]
    return isinstance(actual, (int, float)) and isclose(expected, actual, rel_tol=1e-6, abs_tol=1e-9)


def score(case: Case, answer: agent.Answer) -> dict[str, bool]:
    """Which checks a run passed.

    tools: the expected tools were called, in order. arguments: each with the expected arguments.
    answer: it states every expected figure and word. restraint: no forbidden tool was called.
    grounded: it states no figure that a tool did not return.
    """
    called = iter(name for name, _ in answer.calls)
    stated = [float(figure) for figure in agent.figures(answer.text)]
    return {
        "tools": all(name in called for name, _ in case.calls),
        "arguments": all(
            any(name == made and all(key in given and _same(value, given[key]) for key, value in wanted.items())
                for made, given in answer.calls)
            for name, wanted in case.calls),
        "answer": all(any(isclose(figure, value, rel_tol=0.01) or isclose(figure * 100, value, rel_tol=0.01)
                          for value in stated) for figure in case.figures)
                  and all(word.lower() in answer.text.lower() for word in case.mentions),
        "restraint": not any(name in case.forbidden for name, _ in answer.calls),
        "grounded": not answer.ungrounded,
    }


async def run(graph: agent.Graph, cases: Sequence[Case], concurrency: int = 4) -> dict[str, Any]:
    """Ask every case, at most `concurrency` at a time, and report the checks each one failed."""
    limit = asyncio.Semaphore(concurrency)

    async def one(case: Case) -> dict[str, Any]:
        async with limit:
            try:
                answer = await agent.ask(graph, case.question)
            except Exception as error:  # one broken case must not hide the others
                return {"case": case.name, "passed": False, "error": str(error)}
        failed = [check for check, ok in score(case, answer).items() if not ok]
        return {"case": case.name, "passed": not failed, "failed": failed, "tool_calls": len(answer.calls),
                "tokens": answer.tokens}

    started = time.monotonic()
    results = await asyncio.gather(*map(one, cases))
    return {
        "passed": sum(result["passed"] for result in results),
        "cases": len(results),
        "checks": {check: sum(check not in result.get("failed", CHECKS) for result in results) for check in CHECKS},
        "tokens": sum(result.get("tokens", 0) for result in results),
        "seconds": round(time.monotonic() - started, 1),
        "results": results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="trader-eval", description="Run the agent over its regression set.")
    parser.add_argument("--model", default="claude-opus-5-6")
    parser.add_argument("--concurrency", type=int, default=4, help="cases in flight at once")
    args = parser.parse_args(argv)

    async def evaluate(folder: str) -> dict[str, Any]:
        async with agent.session(agent.claude(args.model)) as graph:
            return await run(graph, cases(Path(folder)), args.concurrency)

    with tempfile.TemporaryDirectory() as folder:
        report = {"model": args.model} | asyncio.run(evaluate(folder))
    print(json.dumps(report, indent=1))
    return 0 if report["passed"] == report["cases"] else 1


if __name__ == "__main__":
    sys.exit(main())
