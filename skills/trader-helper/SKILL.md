---
name: trader-helper
description: Use when pricing or valuing options, checking how a quoted option position performed over price history, sizing a position, recording fills or checking a drawdown limit, checking US market hours, or waiting for a time or price level.
---

# trader-helper

The `trader` command prints one JSON object per call. Run `trader <command> -h` for flags. It places no orders: get quotes and price bars from your broker tools and pass them in.

| Task | Command |
| --- | --- |
| Current market-state measures from daily bars | `trader state --bars FILE [--vol-bars FILE]` |
| Replay a quoted position over past days, to expiry | `trader replay --bars FILE --spot S --leg KIND:STRIKE:PRICE --days N [--when COND] [--window N] [--vol-bars FILE --pricing vol]` |
| Replay the rest of the session from a time of day | `trader intraday --bars FILE --at HH:MM [--when COND] [--spot S --leg ...]` |
| Value a position after a move, before expiry | `trader scenario --spot S --leg ... --days N --moves ... --after ...` |
| Replay a take-profit, stop or time exit on an option's own intraday bars | `trader exits --bars FILE --at HH:MM [--take X] [--stop X] [--until HH:MM]` |
| The same on one same-day contract per session, picked by strike distance | add `--underlying FILE --kind call|put --otm PCT [--when COND]`, with `--bars` holding contracts under OCC symbols |
| Contracts in a saved option chain near a delta or the money | `trader chain call|put --chain FILE --spot S [--expiry YYYY-MM-DD] [--delta D]` |
| Chance of finishing beyond or touching a level | `trader prob --spot S --level L --days N --vol V` |
| Contracts that maximise log growth above a floor | `trader size --wealth W --floor F --cost C --replay FILE` (file from `replay --save`) |
| Check a purchase against the drawdown floor | `trader journal check --cost C` |
| Record a fill or deposit | `trader journal buy|sell SYMBOL QTY PRICE [--fees F] [--note TEXT]`, `trader journal deposit AMOUNT` |
| Account state and performance | `trader journal status` |
| Market hours, holidays, sessions left to a date | `trader market [--through YYYY-MM-DD]` |
| Block until a time or price level | `trader wait --until open|close|HH:MM [--when 'SYM<=X'] [--source alphavantage | --quote-cmd CMD]` |
| Option value, greeks, implied volatility | `trader price`, `trader iv` |

Notes:

- Replay results are payoff divided by premium: 1.0 breaks even. Read the `warnings` field.
- `replay --days` counts trading sessions; `price`, `iv`, `scenario`, `chain` and `prob --days` count calendar days.
- Record fills with the price the broker reported. Record an expiry as a sell at 0.
- Run `trader wait` in the background so it wakes you once.
- Saved broker responses load as they are: gap-fill (`interpolated`) bars are dropped. When a file holds several symbols, pick one with `FILE#SYMBOL`.
- To line `replay` entries up by session rather than date, filter on `left` (sessions left in the month): `--when 'month==6' --when 'left==0' --days 3`.
