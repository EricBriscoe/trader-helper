# trader-helper

Small command-line tools for an AI agent that trades options, or for the person supervising one: option math, replaying a quoted position over price history, position sizing, a trade journal with a drawdown floor, market sessions, and alerts.

It places no orders. You hand it quotes and files of price bars, and it hands back JSON. The only thing it fetches itself is a live price while waiting on an alert, and only if you ask it to.

The core has no dependencies, just Python 3.11 or newer.

```
uv tool install git+https://github.com/EricBriscoe/trader-helper
```

## Commands

Every command prints one JSON object. Run `trader <command> -h` for all flags.

### `trader state`

Current values of the market-state measures that `replay` can filter on.

```
trader state --bars spy_daily.csv --vol-bars vix_daily.csv
```

### `trader replay`

Replays a quoted option position over past days, held to expiry. Results are payoff divided by premium, so 1.0 breaks even.

```
trader replay --bars spy_daily.csv --vol-bars vix_daily.csv \
  --spot 100 --leg put:95:1.20 --days 10 --when 'ret5<=-2' --window 5 --pricing vol
```

A leg is `KIND:STRIKE:PRICE`. Several `--leg` flags make a combined position. `--days` counts trading sessions to expiry.

| `--when` filter | Meaning |
| --- | --- |
| `ret5<=-2` | percent return over the last 5 sessions |
| `rv20>=15` | annualised realized volatility over 20 sessions, in percent |
| `dd252>=10` | percent below the highest close of the last 252 sessions |
| `gap<=-1` | percent from the prior close to the open |
| `vix>=30` | close of the volatility index in `--vol-bars` |
| `month==6`, `dow==0` | calendar month, day of week (Monday is 0) |
| `left==0` | trading sessions left in the month, by the exchange calendar: 0 on its last session |

| Output | Meaning |
| --- | --- |
| `matching_days` | every day that matched the filters |
| `independent_episodes` | matching days whose holding periods do not overlap, with a 90% interval for the mean |
| `all_days_baseline` | the same position with no filter |
| `same_calendar_window` | with `--window N`, one average per year for dates within N days of today's |
| `by_period` | independent episodes split into early, middle and late years |
| `warnings` | notes on sample size and pricing |

`--pricing quote` charges the quoted premium, as a share of spot, on every past day. `--pricing vol` reprices each leg on each past day from the volatility index, keeping the quote's ratio of implied volatility to the index.

`--window` compares calendar dates. To line entries up by trading session instead, filter on `left` and let `--days` set the exit: `--when 'month==6' --when 'left==0' --days 3` enters at the last close of each June and holds to the third session of July.

Bars can be CSV or JSON. The loader finds the columns under the usual names (`date` or `begins_at`, `close` or `close_price`, and so on), so a saved broker response, a FRED download or an Alpha Vantage response usually works as is. A bar the provider marks `interpolated` is dropped: it fills a gap in the provider's data, and no trade happened at it. When a file holds bars for several symbols, name one after a `#`, as in `--bars response.json#SPY`.

### `trader intraday`

The same for the rest of the trading day, for options that expire at the close.

```
trader intraday --bars spy_5m.json --at 13:00 --when 'range60<=1' \
  --spot 100 --leg call:101:0.30 --leg put:99:0.30
```

`--when` describes the session up to the entry: `range60` (high-to-low range of the last 60 minutes, as a percent of price), `fromopen`, `fromhigh`, `fromlow`, `gap`, `dow`, `month`.

The output has `move_to_close_pct` (the distribution of the move from the entry to the close, for matching sessions and for all sessions), `payoff_multiple` when legs are given, and `premium_pct_of_spot`. Leave out `--leg` to get the move distribution alone.

Bar timestamps with a UTC offset are converted to Eastern. Bars outside the regular session are dropped, including after 1:00 PM on half days, and a day still in progress is not scored.

### `trader scenario`

What a quoted position is worth after a move in the underlying, before expiry. Each leg keeps the implied volatility of its quote.

```
trader scenario --spot 100 --leg put:95:1.20 --days 10 --moves -4 -2 0 2 --after 0 3
```

### `trader exits`

Replays an entry and exit rule over saved intraday bars of an option's own price. Results are sale price divided by entry price.

```
trader exits --bars option_5m.json --at 10:00 --take 2 --stop 0.5 --until 15:30
```

It buys at the open of the first bar at or after `--at` in each session, and sells at `--take` or `--stop` times the entry price, or at `--until`. With no exit it sells at the session's last bar. When one bar spans both levels the stop is taken first, and a bar that opens beyond a level fills at its open. Repeat `--bars` for several contracts. A saved response holding several contracts is read whole.

With bars of the underlying it trades one contract per session, chosen the way an order would be:

```
trader exits --bars options_5m.json --underlying spy_5m.json --kind call --otm 0.5 \
  --at 13:00 --when 'range60<=1' --take 2 --until 15:30
```

Each session it takes the `--kind` expiring that day whose strike is nearest `--otm` percent out of the money at the entry, in sessions matching `--when` (the same filters as `intraday`). Contracts are told apart by OCC symbol, such as `SPY270115P00095000`. A session is skipped when the nearest strike on file is more than half the strike spacing from the wanted one, because a nearer contract may exist that the files do not hold. This is `intraday` with what the option really cost on each day.

### `trader chain`

Lists the contracts in a saved option chain nearest a target delta, or nearest the money, with mid, spread, implied volatility and delta. Each row includes a `leg` string to pass to the other commands.

```
trader chain put --chain chain.json --spot 100 --expiry 2027-01-15 --delta 0.25
```

The file can be CSV or JSON with a strike, type, bid and ask per contract, under the usual names.

### `trader prob`

The chance that the underlying finishes beyond a level, or touches it before expiry, for a lognormal price with no drift.

```
trader prob --spot 100 --level 105 --days 30 --vol 25
```

### `trader size`

The whole number of contracts that maximises expected log growth of the money above a floor.

```
trader replay ... --save replay.json
trader size --wealth 5000 --floor 500 --cost 120 --replay replay.json
```

Or pass equally likely outcomes directly with `--multiples 0 0 0 2 5`.

### `trader journal`

An append-only file of deposits and fills. It derives cash, open positions at cost, realized profit per trade, a performance summary, the high-water mark, the floor, and the cash still available to put at risk.

```
trader journal deposit 5000
trader journal check --cost 120
trader journal buy  'SPY 2027-01-15 95P' 1 1.20 --fees 0.05 --note 'entry'
trader journal sell 'SPY 2027-01-15 95P' 1 2.00 --fees 0.05
trader journal status
```

`--max-drawdown 0.9` (the default) puts the floor at 10% of the peak. It is long-only and values open positions at cost. Record an expiry as a sell at 0.

### `trader market` and `trader wait`

```
trader market --through 2027-01-15
trader wait --until open
trader wait --until 15:30 --when 'SPY<=95' --when 'SPY>=105' --source alphavantage
trader wait --when 'SPY<=95' --quote-cmd './quote.sh {symbol}'
```

`market` reports whether the US regular session is open and when that changes, with NYSE holidays and 1:00 PM early closes. `--through` adds the number of sessions left to a date.

`wait` blocks until a time arrives or a price level is crossed, then says which. `--source alphavantage` needs a key in `ALPHAVANTAGE_API_KEY`. `--quote-cmd` is any command that takes the symbol and prints a number. After 5 failed quotes in a row it exits with an error.

### `trader price` and `trader iv`

Black-Scholes value, greeks and implied volatility. `--days` are calendar days.

```
trader price put --spot 100 --strike 95 --days 14 --vol 20
trader iv    put --spot 100 --strike 95 --days 14 --price 1.20
```

## Using it from an agent

**As a Claude Code plugin.** This installs the skill and the MCP server together:

```
/plugin marketplace add EricBriscoe/trader-helper
/plugin install trader-helper@trader-helper
```

**With a shell.** Install the CLI and copy `skills/trader-helper` into the agent's skills folder.

**Over MCP.** Everything except `wait` is also an MCP server (`exits` takes one file of option bars per call):

```
claude mcp add trader-helper -- uvx --from 'git+https://github.com/EricBriscoe/trader-helper[mcp]' trader-mcp
```

**As a library.** `from trader_helper import replay, intraday, scenario, exits, chain, probability, sizing, journal, sessions, blackscholes, bars`.

## The built-in agent

An optional agent answers questions with the same tools. It is a small LangGraph graph: a model, the MCP tools, and a check on the answer.

```
uv tool install 'git+https://github.com/EricBriscoe/trader-helper[agent]'
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
```

### `trader-agent`

```
trader-agent 'What is a 100 call worth with the underlying at 100, 30 days out, at 20% volatility?'
trader-agent --thread research 'And its delta?'
```

It prints the answer, the tool calls it made, and `ungrounded`: any figure in the answer that no tool returned. `--thread` continues a named conversation kept in `agent.sqlite`.

| Guard | What it does |
| --- | --- |
| Grounding check | Every number in the answer must match a tool result, a tool argument or the question, at the precision it is written to. If one does not, the answer goes back to the model, up to twice. What is still unmatched is reported in `ungrounded`. |
| Tool errors | A failed call comes back to the model as text with the reason, so it can correct the call. |
| Result limit | A tool result over 20,000 characters is cut before the model sees it. |
| Step limit | A question that takes more than 25 graph steps stops with an error. |
| Cut-off replies | A reply the model did not finish is an error, not an answer. |

### `trader-eval`

Runs the agent over a small regression set and exits nonzero if a case fails.

```
trader-eval --concurrency 4
```

Each case is a question whose right answer the tools decide. The expected figures are computed by the library on synthetic data, so no model grades another. A case passes when all five checks do.

| Check | Passes when |
| --- | --- |
| `tools` | the expected tools were called, in order |
| `arguments` | each was called with the expected arguments |
| `answer` | the answer states each expected figure to within 1% |
| `restraint` | no forbidden tool was called, such as recording a fill for an order that was never placed |
| `grounded` | the answer states no figure that a tool did not return |

There are 8 cases, one per kind of task, including a two-step chain and a request to place an order. It is a regression check for prompt, model and tool changes, not a benchmark.

## Limits

- `replay` holds to expiry on daily closes and `intraday` holds to the close. Only `exits` models a take-profit or a stop, and it needs bars of the option itself.
- `exits` fills at bar prices with no spread or slippage.
- `--pricing vol` is a model, and `intraday` always charges the quoted premium on past sessions. `exits` with `--underlying` uses each session's own option prices instead.
- The holiday calendar follows the exchange's rules, plus past unscheduled closures. It cannot know future ones.
- The agent's grounding check matches numbers, not meaning. It catches an invented figure, not a real one given the wrong label.

This is not financial advice.

## Development

```
uv run --extra agent pytest
uv run --extra agent mypy
```
