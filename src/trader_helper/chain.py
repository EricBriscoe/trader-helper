"""Read a saved option chain and list the contracts nearest a target delta or strike."""

import csv
import json
from datetime import date
from pathlib import Path

from . import blackscholes

_ALIASES = {
    "strike": ("strike", "strike_price"),
    "kind": ("kind", "type", "option_type", "right", "put_call", "contract_type"),
    "bid": ("bid", "bid_price"),
    "ask": ("ask", "ask_price"),
    "expiry": ("expiry", "expiration", "expiration_date", "expirationdate", "expire_date"),
}


def _flat(row: dict) -> dict:
    """Lower-case keys, with one level of nested objects (such as a quote) merged in."""
    out = {}
    for key, value in row.items():
        out.update(_flat(value) if isinstance(value, dict) else {key.strip().lower(): value})
    return out


def _pick(row: dict, field: str):
    return next((row[name] for name in _ALIASES[field] if row.get(name) not in (None, "")), None)


def _find_rows(node):
    """The first list of objects with a strike anywhere inside a JSON document."""
    if isinstance(node, list) and node and isinstance(node[0], dict) and _pick(_flat(node[0]), "strike") is not None:
        return node
    for child in node.values() if isinstance(node, dict) else node if isinstance(node, list) else ():
        if found := _find_rows(child):
            return found


def load(path: str | Path) -> list[dict]:
    """Contracts as {kind, strike, bid, ask, expiry}; rows without a two-sided quote are skipped."""
    text = Path(path).read_text()
    rows = _find_rows(json.loads(text)) if text.lstrip()[:1] in ("[", "{") else list(csv.DictReader(text.splitlines()))
    contracts = []
    for row in map(_flat, rows or ()):
        strike, kind, bid, ask, expiry = (_pick(row, field) for field in _ALIASES)
        if None in (strike, kind, bid, ask) or float(ask) <= 0:
            continue
        contracts.append({"kind": "call" if str(kind).lower().startswith("c") else "put", "strike": float(strike),
                          "bid": float(bid), "ask": float(ask),
                          "expiry": date.fromisoformat(str(expiry)[:10]) if expiry else None})
    if not contracts:
        raise ValueError(f"{path}: no option contracts with a strike, type, bid and ask found")
    return contracts


def pick(contracts: list[dict], spot: float, kind: str, days: float | None = None, expiry: date | None = None,
         delta: float | None = None, max_price: float | None = None, count: int = 5,
         today: date | None = None) -> dict:
    """The `count` contracts nearest `delta` (or nearest the money), cheapest spreads not assumed.

    `days` are calendar days to expiry; left out, they are counted from `today` to the expiry date.
    """
    expiries = sorted({c["expiry"] for c in contracts if c["expiry"]})
    if expiry is None and len(expiries) > 1:
        raise ValueError(f"the file holds several expiries; choose one of {', '.join(map(str, expiries))}")
    expiry = expiry or (expiries[0] if expiries else None)
    if days is None:
        if not expiry:
            raise ValueError("the file has no expiry dates; give days")
        days = (expiry - (today or date.today())).days
    if days <= 0:
        raise ValueError("days to expiry must be above zero; for an option expiring today give a fraction of a day")
    rows = []
    for contract in contracts:
        mid = (contract["bid"] + contract["ask"]) / 2
        if contract["kind"] != kind or contract["expiry"] not in (expiry, None) or (max_price and contract["ask"] > max_price):
            continue
        try:
            vol = blackscholes.implied_vol(mid, spot, contract["strike"], days / 365, kind)
        except ValueError:  # quoted below intrinsic value
            continue
        rows.append({
            "strike": contract["strike"], "bid": contract["bid"], "ask": contract["ask"], "mid": round(mid, 4),
            "spread_pct_of_mid": round((contract["ask"] - contract["bid"]) / mid * 100, 1),
            "implied_vol_pct": round(vol * 100, 1),
            "delta": round(blackscholes.greeks(spot, contract["strike"], days / 365, vol, kind)["delta"], 3),
            "moneyness_pct": round((contract["strike"] / spot - 1) * 100, 2),
            "leg": f"{kind}:{contract['strike']:g}:{mid:.4g}",
        })
    if not rows:
        raise ValueError("no contract matches")
    distance = (lambda row: abs(abs(row["delta"]) - abs(delta))) if delta else (lambda row: abs(row["moneyness_pct"]))
    nearest = sorted(sorted(rows, key=distance)[:count], key=lambda row: row["strike"])
    return {"expiry": str(expiry) if expiry else None, "days": days, "contracts": nearest}
