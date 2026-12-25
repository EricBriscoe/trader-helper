"""An append-only trade journal that also enforces a drawdown floor.

Each line of the file is one event: a deposit, a buy or a sell. From those the
journal derives cash, open positions at cost, realized profit per closing sale,
the high-water mark and the cash that may still be put at risk. Long positions only.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Any


def record(path: str | Path, action: str, *, amount: float = 0, symbol: str = "", quantity: float = 0,
           price: float = 0, multiplier: float = 100, fees: float = 0, note: str = "",
           at: datetime | None = None) -> dict:
    """Append a deposit (negative amount withdraws), buy or sell, after checking it is possible.

    A fill that breaks the drawdown floor is still recorded, because it happened: `check` is the
    gate to use before ordering. An event that would leave cash negative is refused as a typo.
    """
    event: dict[str, Any] = {"at": (at or datetime.now().astimezone()).isoformat(timespec="seconds"), "action": action}
    if action == "deposit":
        event["amount"] = amount
    elif action in ("buy", "sell"):
        if quantity <= 0 or not symbol or price < 0 or fees < 0:
            raise ValueError("a trade needs a symbol, a positive quantity, and a price and fees of zero or more")
        event |= {"symbol": symbol, "quantity": quantity, "price": price, "multiplier": multiplier, "fees": fees}
    else:
        raise ValueError("action must be 'deposit', 'buy' or 'sell'")
    if note:
        event["note"] = note
    path = Path(path)
    events = _read(path)
    cash = state(events + [event])["cash"]  # raises if the sale exceeds the holding
    if cash < 0 and action != "sell":
        raise ValueError(f"this would leave cash at {cash:.2f}; record a deposit first or check the numbers")
    with path.open("a") as file:
        file.write(json.dumps(event) + "\n")
    return event


def _read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def state(events: list[dict], max_drawdown: float = 0.9) -> dict:
    """Account state after `events`. Open positions are valued at cost, the most a long option can lose."""
    cash = high_water = worst_drawdown = 0.0
    positions: dict[str, list[float]] = {}  # symbol -> [quantity, total cost]
    closed = []
    for event in events:
        if event["action"] == "deposit":
            cash += event["amount"]
            high_water += min(0.0, event["amount"])  # a withdrawal is not a loss
        else:
            symbol, quantity = event["symbol"], event["quantity"]
            gross = quantity * event["price"] * event["multiplier"]
            held = positions.setdefault(symbol, [0.0, 0.0])
            if event["action"] == "buy":
                cash -= gross + event["fees"]
                held[0] += quantity
                held[1] += gross + event["fees"]
            else:
                if quantity > held[0]:
                    raise ValueError(f"cannot sell {quantity:g} {symbol}: only {held[0]:g} held")
                cost = held[1] * quantity / held[0]
                proceeds = gross - event["fees"]
                cash += proceeds
                held[0] -= quantity
                held[1] -= cost
                closed.append({"at": event["at"], "symbol": symbol, "quantity": quantity,
                               "cost": round(cost, 2), "proceeds": round(proceeds, 2),
                               "profit": round(proceeds - cost, 2)})
                if held[0] < 1e-9:
                    del positions[symbol]
        equity = cash + sum(cost for _, cost in positions.values())
        high_water = max(high_water, equity)
        if high_water > 0:
            worst_drawdown = max(worst_drawdown, 1 - equity / high_water)
    wins = [trade["profit"] for trade in closed if trade["profit"] > 0]
    losses = [trade["profit"] for trade in closed if trade["profit"] <= 0]
    at_cost = sum(cost for _, cost in positions.values())
    floor = high_water * (1 - max_drawdown)
    return {
        "cash": round(cash, 2),
        "open_at_cost": round(at_cost, 2),
        "equity_at_cost": round(cash + at_cost, 2),
        "high_water_mark": round(high_water, 2),
        "floor": round(floor, 2),
        "available_to_risk": round(max(0.0, cash - floor), 2),
        "realized_profit": round(sum(trade["profit"] for trade in closed), 2),
        "performance": {
            "closed_trades": len(closed),
            "win_rate": round(len(wins) / len(closed), 3) if closed else None,
            "average_win": round(sum(wins) / len(wins), 2) if wins else None,
            "average_loss": round(sum(losses) / len(losses), 2) if losses else None,
            "profit_factor": round(sum(wins) / -sum(losses), 2) if sum(losses) else None,
            "worst_drawdown": round(worst_drawdown, 3),
        },
        "positions": {symbol: {"quantity": q, "cost": round(cost, 2)} for symbol, (q, cost) in positions.items()},
        "closed_trades": closed,
    }


def load(path: str | Path, max_drawdown: float = 0.9) -> dict:
    return state(_read(Path(path)), max_drawdown)


def check(path: str | Path, cost: float, max_drawdown: float = 0.9) -> dict:
    """Whether spending `cost` on premium keeps the floor in cash."""
    available = load(path, max_drawdown)["available_to_risk"]
    return {"allowed": cost <= available, "cost": cost, "available_to_risk": available}
