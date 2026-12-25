import json
import math
import random
from datetime import date, datetime, time, timedelta
from functools import partial

import pytest

from trader_helper import (bars, blackscholes, chain, cli, exits, intraday, journal, probability, replay, scenario,
                           sessions, sizing, watch)
from trader_helper.sessions import ET


# --- Black-Scholes -----------------------------------------------------------

def test_price_matches_textbook_values():
    assert blackscholes.price(100, 100, 1, 0.2, "call", rate=0.05) == pytest.approx(10.4506, abs=1e-4)
    assert blackscholes.price(100, 100, 1, 0.2, "put", rate=0.05) == pytest.approx(5.5735, abs=1e-4)


def test_expired_option_is_worth_intrinsic():
    assert blackscholes.price(105, 100, 0, 0.2, "call") == 5
    assert blackscholes.price(105, 100, 0, 0.2, "put") == 0
    assert blackscholes.greeks(105, 100, 0, 0.2, "call")["delta"] == 1
    assert blackscholes.greeks(105, 100, 0, 0.2, "put") == {"delta": 0, "gamma": 0, "vega": 0, "theta": 0}


def test_implied_vol_round_trips():
    value = blackscholes.price(100, 98, 5 / 252, 0.2, "put")
    assert blackscholes.implied_vol(value, 100, 98, 5 / 252, "put") == pytest.approx(0.2, abs=1e-6)


def test_implied_vol_rejects_price_below_intrinsic():
    with pytest.raises(ValueError):
        blackscholes.implied_vol(1.0, 110, 100, 0.1, "call")


def test_greeks_agree_with_finite_differences():
    args = (100, 95, 0.25)
    g = blackscholes.greeks(*args, 0.3, "put", rate=0.03)
    bump = lambda spot=100, vol=0.3: blackscholes.price(spot, 95, 0.25, vol, "put", rate=0.03)
    assert g["delta"] == pytest.approx((bump(100.01) - bump(99.99)) / 0.02, abs=1e-5)
    assert g["vega"] == pytest.approx(bump(vol=0.305) - bump(vol=0.295), abs=1e-5)


# --- Bars --------------------------------------------------------------------

def test_load_reads_csv_and_nested_broker_json(tmp_path):
    csv_file = tmp_path / "a.csv"
    csv_file.write_text("Date,Open,High,Low,Close\n2026-01-05,1,3,0.5,2\n2026-01-02,1,1,1,1\n")
    assert [bar.close for bar in bars.load(csv_file)] == [1, 2]

    json_file = tmp_path / "b.json"
    json_file.write_text(json.dumps({"data": {"historicals": [
        {"begins_at": "2026-01-02T00:00:00Z", "open_price": "10", "close_price": "11",
         "high_price": "12", "low_price": "9"}]}}))
    assert bars.load(json_file) == [bars.Bar(date(2026, 1, 2), 10, 12, 9, 11)]


def test_load_reads_a_fred_series_and_skips_missing_days(tmp_path):
    file = tmp_path / "vix.csv"
    file.write_text("observation_date,SERIES\n2027-01-11,20.0\n2027-01-14,.\n2027-01-13,\n2027-01-12,21.5\n")
    assert [(bar.date.day, bar.close) for bar in bars.load(file)] == [(11, 20.0), (12, 21.5)]


def test_load_reads_bars_keyed_by_timestamp(tmp_path):
    file = tmp_path / "av.json"
    file.write_text(json.dumps({"Meta Data": {"2. Symbol": "XYZ"}, "Time Series (5min)": {
        "2027-01-12 09:35:00": {"1. open": "2", "2. high": "4", "3. low": "1", "4. close": "3", "5. volume": "9"},
        "2027-01-12 09:30:00": {"1. open": "1", "2. high": "2", "3. low": "1", "4. close": "2", "5. volume": "9"},
        "2027-01-12 08:00:00": {"1. open": "9", "2. high": "9", "3. low": "9", "4. close": "9", "5. volume": "9"}}}))
    assert bars.load_intraday(file)[date(2027, 1, 12)] == [
        bars.IntradayBar(time(9, 30), 1, 2, 1, 2), bars.IntradayBar(time(9, 35), 2, 4, 1, 3)]


def test_load_rejects_columnar_json_cleanly(tmp_path):
    file = tmp_path / "chart.json"
    file.write_text(json.dumps({"chart": {"result": [{"timestamp": [1, 2], "indicators": {"quote": [{"close": [1, 2]}]}}]}}))
    with pytest.raises(ValueError, match="no list of bars"):
        bars.load(file)


def test_load_reads_compact_dates(tmp_path):
    file = tmp_path / "a.csv"
    file.write_text("date,close\n20261221,1\n20261222,2\n")
    assert [bar.date for bar in bars.load(file)] == [date(2026, 12, 21), date(2026, 12, 22)]


def test_load_refuses_intraday_bars(tmp_path):
    file = tmp_path / "a.csv"
    file.write_text("date,close\n2026-01-02T09:30,1\n2026-01-02T10:00,2\n")
    with pytest.raises(ValueError, match="load_intraday"):
        bars.load(file)


def _quote(stamp, price, **extra):
    """One bar as a broker writes it, with all four prices the same."""
    return {"begins_at": stamp, **{f"{field}_price": price for field in ("open", "high", "low", "close")}} | extra


def test_load_drops_the_providers_gap_fill_bars(tmp_path):
    file = tmp_path / "raw.json"
    file.write_text(json.dumps({"results": [{"symbol": "XYZ", "bars": [
        _quote("2027-01-08T15:00:00Z", "5"),
        _quote("2027-01-11T15:00:00Z", "5", interpolated=True),   # a session the provider holds nothing for
        _quote("2027-01-12T15:00:00Z", "6"),
        _quote("2027-01-12T15:30:00Z", "6", interpolated=True)]}]}))
    loaded = bars.load_intraday(file)
    assert list(loaded) == [date(2027, 1, 8), date(2027, 1, 12)] and len(loaded[date(2027, 1, 12)]) == 1


def test_load_reads_index_bars(tmp_path):
    file = tmp_path / "index.json"
    file.write_text(json.dumps([{"begins_at": "2027-01-11T00:00:00Z", "open_value": "20", "high_value": "22",
                                 "low_value": "19", "close_value": "21"}]))
    assert bars.load(file) == [bars.Bar(date(2027, 1, 11), 20, 22, 19, 21)]


def test_load_asks_which_symbol_when_a_file_holds_several(tmp_path):
    file = tmp_path / "two.json"
    file.write_text(json.dumps({"results": [{"symbol": "AAA", "bars": [_quote("2027-01-11T00:00:00Z", "1")]},
                                            {"symbol": "BBB", "bars": [_quote("2027-01-11T00:00:00Z", "2")]}]}))
    assert bars.load(f"{file}#BBB")[0].close == 2
    for path in (file, f"{file}#CCC"):
        with pytest.raises(ValueError, match="AAA, BBB"):
            bars.load(path)


def test_load_intraday_all_reads_every_contract_that_traded(tmp_path):
    file = tmp_path / "contracts.json"
    file.write_text(json.dumps({"results": [
        {"occ_symbol": "XYZ   270111P00099000", "symbol": "XYZ", "bars": [_quote("2027-01-11T15:30:00", "1")]},
        {"occ_symbol": "XYZ   270111P00100000", "symbol": "XYZ",
         "bars": [_quote("2027-01-11T15:30:00", "2", interpolated=True)]}]}))
    assert list(bars.load_intraday_all(file)) == ["XYZ270111P00099000"]
    unnamed = tmp_path / "option.csv"
    unnamed.write_text("time,close\n2027-01-11T15:30,1\n")
    assert list(bars.load_intraday_all(unnamed)) == [str(unnamed)]


# --- Sessions ----------------------------------------------------------------

def test_2026_holidays_and_early_closes():
    assert sessions.holidays(2026) == {
        date(2026, 1, 1), date(2026, 1, 19), date(2026, 2, 16), date(2026, 4, 3), date(2026, 5, 25),
        date(2026, 6, 19), date(2026, 7, 3), date(2026, 9, 7), date(2026, 11, 26), date(2026, 12, 25)}
    assert sessions.session(date(2026, 12, 24))[1].hour == 13
    assert sessions.session(date(2026, 11, 27))[1].hour == 13
    assert sessions.session(date(2026, 12, 23))[1].hour == 16


def test_past_unscheduled_closures_are_known():
    assert sessions.session(date(2012, 10, 29)) is None
    assert sessions.session(date(2025, 1, 9)) is None
    assert sessions.session(date(2025, 1, 10)) is not None


def test_new_years_day_on_saturday_is_not_observed():
    assert sessions.session(date(2021, 12, 31)) is not None
    assert date(2021, 12, 31) not in sessions.holidays(2021)


def test_status_across_the_christmas_break():
    wednesday = sessions.status(datetime(2026, 12, 23, 10, 0, tzinfo=ET))
    assert wednesday["open"] and wednesday["closes"].startswith("2026-12-23T16:00")
    thursday_evening = sessions.status(datetime(2026, 12, 24, 14, 0, tzinfo=ET))
    assert not thursday_evening["open"] and thursday_evening["opens"].startswith("2026-12-28T09:30")
    before_half_day = sessions.status(datetime(2026, 12, 24, 8, 0, tzinfo=ET))
    assert before_half_day["early_close"] == "13:00"


def test_sessions_until_counts_only_unfinished_sessions():
    assert sessions.sessions_until(datetime(2026, 12, 23, 10, 0, tzinfo=ET), date(2026, 12, 31)) == 6
    assert sessions.sessions_until(datetime(2026, 12, 23, 17, 0, tzinfo=ET), date(2026, 12, 31)) == 5


def test_parse_when():
    now = datetime(2026, 12, 23, 10, 0, tzinfo=ET)
    assert sessions.parse_when("15:25", now) == datetime(2026, 12, 23, 15, 25, tzinfo=ET)
    assert sessions.parse_when("close", now) == datetime(2026, 12, 23, 16, 0, tzinfo=ET)
    assert sessions.parse_when("open", now) == datetime(2026, 12, 24, 9, 30, tzinfo=ET)


# --- Replay ------------------------------------------------------------------

def _bars(closes, start=date(2020, 1, 1)):
    return [bars.Bar(start + timedelta(i), c, c, c, c) for i, c in enumerate(closes)]


def test_replay_payoff_arithmetic():
    # Two entries: the first sees +10% the next day, the second -10%.
    history = _bars([100, 110, 99])
    call = replay.replay(history, [replay.Leg("call", 1.0, 0.05)], days=1)
    assert call["matching_days"]["n"] == 2
    assert call["matching_days"]["mean"] == pytest.approx((0.10 / 0.05 + 0) / 2)
    straddle = replay.replay(history, [replay.Leg("call", 1.0, 0.05), replay.Leg("put", 1.0, 0.05)], days=1)
    assert straddle["matching_days"]["mean"] == pytest.approx(1.0)


def test_replay_filter_and_independent_episodes():
    # A 5% drop on day 1 then a slow recovery; ret1<=-4 matches only day 1.
    history = _bars([100, 95, 96, 97, 98, 99, 100])
    result = replay.replay(history, [replay.Leg.parse("call:95:1.9", spot=95)], days=3, when=["ret1<=-4"])
    assert result["matching_days"]["n"] == 1
    assert result["latest_episodes"] == [{"date": "2020-01-02", "multiple": round((98 / 95 - 1) / 0.02, 2)}]
    # Without a filter, days 0..3 all qualify but only 0 and 3 do not overlap.
    assert replay.replay(history, [replay.Leg("call", 1.0, 0.02)], days=3)["independent_episodes"]["n"] == 2


def test_replay_finds_no_edge_in_fairly_priced_noise():
    rng = random.Random(1)
    daily = 0.01
    closes = [100.0]
    for _ in range(6000):
        closes.append(closes[-1] * math.exp(rng.gauss(-daily * daily / 2, daily)))
    fair = blackscholes.price(1, 1, 5 / 252, daily * math.sqrt(252), "call")
    result = replay.replay(_bars(closes, date(2000, 1, 1)), [replay.Leg("call", 1.0, fair)], days=5)
    low, high = result["independent_episodes"]["mean_90pct_interval"]
    assert low < 1 < high
    assert not any("baseline" in warning for warning in result["warnings"])


def test_vol_pricing_removes_the_cheap_quote_illusion():
    # Calm history with one violent stretch, and a volatility index that tracks it.
    rng = random.Random(2)
    closes, index = [100.0], []
    for day in range(3000):
        daily = 0.03 if day % 300 < 30 else 0.007
        index.append(daily * math.sqrt(252) * 100)
        closes.append(closes[-1] * math.exp(rng.gauss(-daily * daily / 2, daily)))
    index.append(0.007 * math.sqrt(252) * 100)
    history = _bars(closes, date(2000, 1, 1))
    vol_bars = _bars(index, date(2000, 1, 1))
    calm_price = blackscholes.price(1, 1, 3 / 252, 0.007 * math.sqrt(252), "put")
    legs = [replay.Leg("put", 1.0, calm_price)]
    args = dict(days=3, when=["vix>=40"], vol_bars=vol_bars)
    quoted = replay.replay(history, legs, pricing="quote", **args)
    repriced = replay.replay(history, legs, pricing="vol", **args)
    assert quoted["independent_episodes"]["mean"] > 2.5       # today's calm premium on violent days
    assert 0.6 < repriced["independent_episodes"]["mean"] < 1.5  # charged what those days cost
    assert any("Quote pricing" in warning for warning in quoted["warnings"])


def test_same_calendar_window_averages_each_year_once():
    history = _bars([100 + (i % 7) for i in range(365 * 3)], date(2020, 1, 1))
    result = replay.replay(history, [replay.Leg("call", 1.0, 0.01)], days=2, window=5, asof=date(2022, 6, 15))
    assert result["same_calendar_window"]["n"] == 3


def test_same_calendar_window_straddles_new_year():
    history = _bars([100.0] * 800, date(2020, 1, 1))
    result = replay.replay(history, [replay.Leg("call", 1.0, 0.01)], days=1, window=3, asof=date(2021, 12, 31))
    # Windows around Dec 31 of 2020 and 2021 are complete; Dec 31 2019 catches only early January 2020.
    assert result["same_calendar_window"]["n"] == 3


def test_replay_enters_a_fixed_number_of_sessions_before_month_end():
    days = [day for n in range(120) if sessions.session(day := date(2026, 5, 1) + timedelta(n))]
    history = [bars.Bar(day, 100, 100, 100, 100) for day in days]   # through Friday 28 August
    dates = lambda *when: [episode["date"] for episode in replay.replay(
        history, [replay.Leg("call", 1.0, 0.01)], days=1, when=when)["latest_episodes"]]
    assert dates("left==0") == ["2026-05-29", "2026-06-30", "2026-07-31"]
    assert dates("month==6", "left==1") == ["2026-06-29"]
    assert replay.market_state(history)["left"] == 1   # Monday 31 August is still to come


def test_asof_hides_everything_after_it():
    history = _bars([100 + (i % 5) for i in range(200)])
    cut = history[99].date
    limited = replay.replay(history, [replay.Leg("call", 1.0, 0.01)], days=2, asof=cut)
    assert limited["matching_days"] == replay.replay(history[:100], [replay.Leg("call", 1.0, 0.01)], days=2)["matching_days"]
    assert limited["history"].endswith(str(cut))


def test_market_state_reports_the_filterable_features():
    history = _bars([100] * 300 + [92, 96])
    state = replay.market_state(history, _bars([20] * 301 + [30]))
    assert state["ret1"] == pytest.approx(4.35) and state["ret3"] == -4.0
    assert state["dd252"] == 4.0 and state["vix"] == 30
    assert state["index_implied_daily_move"] == pytest.approx(30 / math.sqrt(252), abs=0.01)
    # The same numbers work as a filter that matches today.
    result = replay.replay(history + _bars([96], history[-1].date + timedelta(1)),
                           [replay.Leg("call", 1.0, 0.01)], days=1, when=["ret3<=-4", "dd252>=4"])
    assert result["latest_episodes"][-1]["date"] == str(history[-1].date)


def test_market_state_omits_what_it_cannot_know():
    assert set(replay.market_state(_bars([100, 101]))) == {"asof", "close", "ret1", "gap", "left"}


def test_asof_before_the_first_bar_is_an_error():
    for call in (lambda: replay.market_state(_bars([1, 2]), asof=date(2019, 1, 1)),
                 lambda: replay.replay(_bars([1, 2, 3]), [replay.Leg("call", 1.0, 0.01)], 1, asof=date(2019, 1, 1))):
        with pytest.raises(ValueError, match="no bars on or before"):
            call()


@pytest.mark.parametrize("leg", ["put:95:0", "put:0:1", "swap:95:1"])
def test_leg_rejects_nonsense(leg):
    with pytest.raises(ValueError):
        replay.Leg.parse(leg, spot=100)


def test_unknown_feature_is_an_error():
    with pytest.raises(ValueError, match="unknown feature"):
        replay.replay(_bars([1, 2, 3]), [replay.Leg("call", 1.0, 0.01)], days=1, when=["rsi14<=30"])


# --- Intraday ----------------------------------------------------------------

def _session(prices, last=time(16, 0)):
    """30-minute bars ending at `last`: opens are `prices[:-1]`, the final close is `prices[-1]`."""
    start = datetime.combine(date(2026, 1, 5), last) - timedelta(minutes=30 * (len(prices) - 1))
    return [bars.IntradayBar((start + timedelta(minutes=30 * i)).time(), a, max(a, b), min(a, b), b)
            for i, (a, b) in enumerate(zip(prices, prices[1:]))]


def test_load_intraday_converts_utc_to_eastern_and_drops_extended_hours(tmp_path):
    file = tmp_path / "bars.json"
    file.write_text(json.dumps([
        {"begins_at": "2027-01-12T14:00:00Z", "close_price": "1"},   # 09:00 Eastern, pre-market
        {"begins_at": "2027-01-12T15:00:00Z", "close_price": "3"},   # 10:00
        {"begins_at": "2027-01-12T14:30:00Z", "close_price": "2"},   # 09:30
        {"begins_at": "2027-01-12T21:00:00Z", "close_price": "4"},   # 16:00, after the close
    ]))
    loaded = bars.load_intraday(file)
    assert [(bar.start, bar.close) for bar in loaded[date(2027, 1, 12)]] == [(time(9, 30), 2), (time(10, 0), 3)]


def test_load_intraday_stops_at_one_pm_on_a_half_day_and_skips_holidays(tmp_path):
    file = tmp_path / "bars.csv"
    file.write_text("time,close\n2026-12-24T12:30,1\n2026-12-24T13:00,2\n2026-12-25T10:00,3\n")
    assert list(bars.load_intraday(file).items()) == [(date(2026, 12, 24), [bars.IntradayBar(time(12, 30), 1, 1, 1, 1)])]


def test_rest_of_session_move_and_payoff():
    # Entry at 15:00 is the open of the third bar: 102 in both sessions.
    sessions_ = {date(2026, 1, 5): _session([100, 101, 102, 103, 104.04]),   # +2% into the close
                 date(2026, 1, 6): _session([100, 101, 102, 101, 99.96])}    # -2%
    result = intraday.rest_of_session(sessions_, time(15, 0), [replay.Leg("call", 1.0, 0.01)])
    assert result["move_to_close_pct"]["all_sessions"]["mean_abs"] == pytest.approx(2.0)
    assert result["payoff_multiple"]["all_sessions"]["mean"] == pytest.approx(1.0)
    assert result["premium_pct_of_spot"] == 1.0


def test_rest_of_session_filters_on_the_recent_range():
    calm = _session([100, 100.1, 100.0, 100.1, 100.0])
    wild = _session([100, 103, 100, 103, 100])
    sessions_ = {date(2026, 1, 5): calm, date(2026, 1, 6): wild}
    result = intraday.rest_of_session(sessions_, time(15, 30), when=["range60<=0.5"])
    assert result["move_to_close_pct"]["matching_sessions"]["n"] == 1
    assert result["latest_matching"] == [{"date": "2026-01-05", "move_pct": -0.1}]
    assert "payoff_multiple" not in result


def test_rest_of_session_gap_uses_the_prior_close():
    sessions_ = {date(2026, 1, 5): _session([100, 100, 100]), date(2026, 1, 6): _session([98, 98, 99])}
    result = intraday.rest_of_session(sessions_, time(15, 0), when=["gap<=-1"])
    assert [row["date"] for row in result["latest_matching"]] == ["2026-01-06"]


def test_rest_of_session_ignores_a_day_still_in_progress():
    full = _session([100, 101, 102, 103, 104])
    sessions_ = {date(2026, 1, 5): full, date(2026, 1, 6): _session([100, 100, 100.1], last=time(11, 30))}
    result = intraday.rest_of_session(sessions_, time(11, 0))
    assert result["history"] == "2026-01-05 to 2026-01-05"
    assert result["move_to_close_pct"]["all_sessions"]["n"] == 1


def test_a_missing_bar_does_not_make_a_short_session_look_complete():
    t = lambda h, m: bars.IntradayBar(time(h, m), 1, 1, 1, 1)
    short = {date(2026, 1, 5): [t(9, 30), t(9, 40), t(9, 45), t(15, 50)]}
    with pytest.raises(ValueError, match="no complete session"):
        intraday.rest_of_session(short, time(9, 30))


def test_half_day_counts_as_complete_at_one_pm():
    half_day = {date(2026, 12, 24): _session([100, 101, 102], last=time(13, 0))}
    assert intraday.rest_of_session(half_day, time(12, 0))["move_to_close_pct"]["all_sessions"]["n"] == 1


def test_cli_intraday(tmp_path, capsys):
    file = tmp_path / "bars.csv"
    file.write_text("time,open,high,low,close\n2026-01-05T15:00,100,101,100,101\n2026-01-05T15:30,101,102,101,102\n")
    assert cli.main(["intraday", "--bars", str(file), "--at", "15:30", "--spot", "101", "--leg", "call:101:0.5"]) == 0
    assert json.loads(capsys.readouterr().out)["payoff_multiple"]["all_sessions"]["mean"] == pytest.approx(2.0)


# --- Scenario ----------------------------------------------------------------

def test_scenario_reprices_the_quote_and_values_moves():
    leg = replay.Leg.parse("put:98:0.60", spot=100)
    result = scenario.scenario(100, [leg], days=5, moves=[-1, 0], after=[0, 5])
    unchanged, = [row for row in result["grid"] if row["move_pct"] == 0]
    assert unchanged["after_0d"] == {"value": pytest.approx(0.60, abs=1e-3), "multiple": 1.0}
    assert unchanged["after_5d"]["value"] == 0                      # expires out of the money
    down, = [row for row in result["grid"] if row["move_pct"] == -1]
    assert down["spot"] == 99.0 and down["after_0d"]["value"] > 0.60
    assert down["after_5d"]["value"] == 0                           # 99 is still above the strike
    vol, = result["implied_vol_pct"]
    assert blackscholes.price(100, 98, 5 / 365, vol / 100, "put") == pytest.approx(0.60, abs=2e-3)


def test_scenario_at_expiry_is_intrinsic_value():
    result = scenario.scenario(100, [replay.Leg.parse("call:100:2", 100), replay.Leg.parse("put:100:2", 100)],
                               days=5, moves=[-10, 10], after=[5])
    assert [row["after_5d"]["value"] for row in result["grid"]] == [pytest.approx(10), pytest.approx(10)]


def test_scenario_rejects_a_date_past_expiry():
    with pytest.raises(ValueError, match="later than expiry"):
        scenario.scenario(100, [replay.Leg.parse("call:100:2", 100)], days=2, moves=[0], after=[3])


# --- Sizing ------------------------------------------------------------------

def test_size_matches_kelly_for_a_binary_bet():
    # 40% chance of 4x: Kelly fraction = (0.4 * 3 - 0.6) / 3 = 0.2 of the surplus.
    result = sizing.size(wealth=1100, floor=100, cost=10, multiples=[4, 4, 0, 0, 0])
    assert result["contracts"] == 20


def test_size_buys_nothing_without_an_edge():
    assert sizing.size(wealth=1000, floor=100, cost=50, multiples=[2, 0, 0])["contracts"] == 0


def test_size_terminates_and_stays_within_the_surplus_when_no_outcome_loses():
    assert sizing.size(10000, 5000, 100, [1.2, 2.0, 3.0])["contracts"] == 50
    assert sizing.size(1000, 900, 100, [0.95, 0.95, 3.0])["contracts"] == 1


def test_size_never_spends_the_floor():
    result = sizing.size(wealth=1000, floor=900, cost=60, multiples=[50, 0])
    assert result["contracts"] == 1


# --- Journal -----------------------------------------------------------------

def test_journal_tracks_profit_high_water_mark_and_floor(tmp_path):
    file = tmp_path / "journal.jsonl"
    journal.record(file, "deposit", amount=1000)
    journal.record(file, "buy", symbol="XYZ 95P", quantity=1, price=1.50, fees=0.05)
    assert not journal.check(file, cost=950)["allowed"]
    journal.record(file, "sell", symbol="XYZ 95P", quantity=1, price=2.50, fees=0.05)
    state = journal.load(file)
    assert state["realized_profit"] == pytest.approx(99.90)
    assert state["cash"] == state["high_water_mark"] == pytest.approx(1099.90)
    assert state["floor"] == pytest.approx(109.99)
    assert state["available_to_risk"] == pytest.approx(989.91)
    assert state["positions"] == {}


def test_journal_performance_summary(tmp_path):
    file = tmp_path / "journal.jsonl"
    journal.record(file, "deposit", amount=1000)
    for cost, sale in ((1.0, 3.0), (1.0, 0.0), (2.0, 1.0)):   # +200, -100, -100
        journal.record(file, "buy", symbol="X", quantity=1, price=cost)
        journal.record(file, "sell", symbol="X", quantity=1, price=sale)
    assert journal.load(file)["performance"] == {
        "closed_trades": 3, "win_rate": 0.333, "average_win": 200.0, "average_loss": -100.0,
        "profit_factor": 1.0, "worst_drawdown": round(200 / 1200, 3)}
    assert journal.load(tmp_path / "missing.jsonl")["performance"]["win_rate"] is None


def test_journal_floor_holds_after_losses(tmp_path):
    file = tmp_path / "journal.jsonl"
    journal.record(file, "deposit", amount=1000)
    journal.record(file, "buy", symbol="X", quantity=9, price=1.0)
    journal.record(file, "sell", symbol="X", quantity=9, price=0.0)
    state = journal.load(file)
    assert state["cash"] == 100 and state["available_to_risk"] == 0
    assert not journal.check(file, cost=1)["allowed"]


def test_journal_refuses_impossible_events(tmp_path):
    file = tmp_path / "journal.jsonl"
    journal.record(file, "deposit", amount=1000)
    for bad in (dict(action="buy", symbol="X", quantity=50, price=1.0),      # costs 5000
                dict(action="buy", symbol="X", quantity=1, price=-50),
                dict(action="deposit", amount=-5000)):
        with pytest.raises(ValueError):
            journal.record(file, **bad)
    assert journal.load(file)["cash"] == 1000


def test_journal_closes_fractional_positions_cleanly(tmp_path):
    file = tmp_path / "journal.jsonl"
    journal.record(file, "deposit", amount=100)
    journal.record(file, "buy", symbol="X", quantity=0.1, price=1, multiplier=1)
    journal.record(file, "buy", symbol="X", quantity=0.2, price=1, multiplier=1)
    journal.record(file, "sell", symbol="X", quantity=0.3, price=1, multiplier=1)
    assert journal.load(file)["positions"] == {}


def test_journal_withdrawal_is_not_a_drawdown(tmp_path):
    file = tmp_path / "journal.jsonl"
    journal.record(file, "deposit", amount=5000)
    journal.record(file, "deposit", amount=-4000)
    state = journal.load(file)
    assert state["performance"]["worst_drawdown"] == 0 and state["high_water_mark"] == 1000
    assert state["performance"]["profit_factor"] is None


def test_journal_records_an_expiry_even_when_fees_exceed_cash(tmp_path):
    file = tmp_path / "journal.jsonl"
    journal.record(file, "deposit", amount=120)
    journal.record(file, "buy", symbol="X", quantity=1, price=1.20)
    journal.record(file, "sell", symbol="X", quantity=1, price=0, fees=0.05)
    state = journal.load(file)
    assert state["cash"] == -0.05 and state["performance"]["profit_factor"] == 0


def test_journal_refuses_to_sell_more_than_held(tmp_path):
    file = tmp_path / "journal.jsonl"
    journal.record(file, "deposit", amount=1000)
    journal.record(file, "buy", symbol="X", quantity=1, price=1.0)
    with pytest.raises(ValueError, match="only 1 held"):
        journal.record(file, "sell", symbol="X", quantity=2, price=1.0)
    assert len(file.read_text().splitlines()) == 2


# --- Watch -------------------------------------------------------------------

def test_watch_fires_on_the_first_condition_met(tmp_path):
    feed = tmp_path / "price"
    feed.write_text("101")
    naps = []

    def sleep(seconds):
        naps.append(seconds)
        feed.write_text("94.9")

    get_quote = partial(watch.quote, f"cat {feed} # {{symbol}}")
    result = watch.watch(["XYZ<=95", "XYZ>=105"], get_quote, interval=20, sleep=sleep)
    assert result["fired"] == "XYZ<=95" and result["quotes"] == {"XYZ": 94.9}
    assert naps == [20]


def test_watch_returns_at_the_deadline(tmp_path):
    past = datetime.now().astimezone() - timedelta(seconds=1)
    assert watch.watch(until=past, sleep=lambda _: None)["fired"] == "time"


def test_watch_gives_up_after_repeated_quote_failures():
    with pytest.raises(RuntimeError, match="5 quote failures"):
        watch.watch(["XYZ<=1"], partial(watch.quote, "false {symbol}"), sleep=lambda _: None)


def test_alphavantage_source_needs_a_key(monkeypatch):
    monkeypatch.delenv("ALPHAVANTAGE_API_KEY", raising=False)
    with pytest.raises(ValueError, match="ALPHAVANTAGE_API_KEY"):
        watch.watch(["XYZ>=1"], watch.alphavantage)


def test_quote_shell_quotes_the_symbol():
    assert watch.quote("echo {symbol} 12.5", "; echo 99") == 12.5


def test_quote_command_may_contain_braces():
    assert watch.quote("echo {symbol} 5 | awk '{print $2}'", "XYZ") == 5


def test_waits_are_exact_across_a_clock_change():
    friday_evening = datetime(2026, 3, 6, 17, 0, tzinfo=ET)   # clocks go forward on Sunday March 8
    assert sessions.status(friday_evening)["seconds_until_change"] == 64 * 3600 + 30 * 60 - 3600


# --- CLI ---------------------------------------------------------------------

def test_cli_replay_then_size(tmp_path, capsys):
    file = tmp_path / "bars.csv"
    file.write_text("date,close\n" + "\n".join(
        f"{date(2020, 1, 1) + timedelta(i)},{100 + 3 * math.sin(i / 3)}" for i in range(400)))
    saved = tmp_path / "replay.json"
    assert cli.main(["replay", "--bars", str(file), "--spot", "100", "--leg", "call:101:0.5", "--days", "3",
                     "--save", str(saved)]) == 0
    assert "episode_multiples" not in json.loads(capsys.readouterr().out)
    assert cli.main(["size", "--wealth", "1300", "--floor", "130", "--cost", "50", "--replay", str(saved)]) == 0
    assert json.loads(capsys.readouterr().out)["contracts"] >= 0


def test_cli_size_rejects_a_file_that_is_not_a_saved_replay(tmp_path, capsys):
    file = tmp_path / "other.json"
    file.write_text("{}")
    assert cli.main(["size", "--wealth", "1000", "--floor", "100", "--cost", "50", "--replay", str(file)]) == 1
    assert "replay --save" in json.loads(capsys.readouterr().out)["error"]


def test_mcp_tools_report_the_reason_for_an_error():
    import asyncio
    from trader_helper.mcp_server import server
    from mcp.server.mcpserver.exceptions import ToolError
    with pytest.raises(ToolError, match="later than expiry"):
        asyncio.run(server.call_tool("position_scenario", {"spot": 100, "legs": ["put:95:1.2"], "days": 10,
                                                           "after": [20]}))
    assert len(asyncio.run(server.list_tools())) == 14


def test_cli_reports_errors_as_json(capsys):
    assert cli.main(["iv", "call", "--spot", "110", "--strike", "100", "--days", "30", "--price", "1"]) == 1
    assert "error" in json.loads(capsys.readouterr().out)


# --- probability, chain, exits -----------------------------------------------

def test_probability_matches_simulation():
    result = probability.probability(100, 105, 30, 0.25)
    rng, steps, runs = random.Random(1), 400, 4000
    step_sd = 0.25 * math.sqrt(30 / 365 / steps)
    finished = touched = 0
    for _ in range(runs):
        level, high = 0.0, 0.0
        for _ in range(steps):
            level += rng.gauss(-step_sd ** 2 / 2, step_sd)
            high = max(high, level)
        finished += level >= math.log(1.05)
        touched += high >= math.log(1.05)
    assert result["direction"] == "above"
    assert result["finish_beyond_pct"] == pytest.approx(finished / runs * 100, abs=2)
    assert result["touch_pct"] == pytest.approx(touched / runs * 100, abs=3)   # discrete steps touch slightly less


def test_probability_is_symmetric_in_log_terms_and_bounded():
    below = probability.probability(100, 95, 30, 0.25)
    assert below["direction"] == "below" and 0 < below["finish_beyond_pct"] < below["touch_pct"] < 100
    assert probability.probability(100, 100, 30, 0.25)["touch_pct"] == 100
    with pytest.raises(ValueError):
        probability.probability(100, 0, 30, 0.25)


def _chain_file(tmp_path, expiries=("2027-01-15",)):
    rows = [{"instrument": {"strike_price": str(strike), "type": kind, "expiration_date": expiry},
             "quote": {"bid_price": f"{value * 0.98:.4f}", "ask_price": f"{value * 1.02:.4f}"}}
            for expiry in expiries for kind in ("call", "put") for strike in range(90, 111, 2)
            for value in [blackscholes.price(100, strike, 30 / 365, 0.2, kind)]]
    rows.append({"instrument": {"strike_price": "100", "type": "call", "expiration_date": expiries[0]}, "quote": {}})
    file = tmp_path / "chain.json"
    file.write_text(json.dumps({"results": rows}))
    return file


def test_chain_picks_nearest_delta(tmp_path):
    result = chain.pick(chain.load(_chain_file(tmp_path)), 100, "put", delta=0.25, count=3, today=date(2026, 12, 16))
    assert result["days"] == 30 and len(result["contracts"]) == 3
    middle = result["contracts"][1]
    assert middle["strike"] == 96 and middle["delta"] == pytest.approx(-0.24, abs=0.02)
    assert middle["implied_vol_pct"] == pytest.approx(20, abs=0.2) and middle["spread_pct_of_mid"] == 4.0
    assert replay.Leg.parse(middle["leg"], 100).kind == "put"


def test_chain_defaults_to_the_money_and_needs_one_expiry(tmp_path):
    result = chain.pick(chain.load(_chain_file(tmp_path)), 100, "call", days=30, count=1)
    assert [row["strike"] for row in result["contracts"]] == [100]
    several = chain.load(_chain_file(tmp_path, ("2027-01-15", "2027-02-19")))
    with pytest.raises(ValueError, match="several expiries"):
        chain.pick(several, 100, "call", days=30)
    assert chain.pick(several, 100, "call", days=30, expiry=date(2027, 2, 19))["expiry"] == "2027-02-19"


def test_chain_rejects_a_file_without_contracts(tmp_path):
    file = tmp_path / "empty.json"
    file.write_text("{}")
    with pytest.raises(ValueError, match="no option contracts"):
        chain.load(file)


def _option_day(prices):
    """Bars from (open, high, low, close) tuples, half an hour apart from 09:30."""
    return [bars.IntradayBar(time(9 + (30 + 30 * i) // 60, (30 + 30 * i) % 60), *p) for i, p in enumerate(prices)]


def test_exits_take_stop_time_and_last_bar():
    days = {
        date(2027, 1, 4): _option_day([(1, 1.2, 0.9, 1.1), (1.1, 2.4, 1.0, 2.2)]),            # reaches 2x
        date(2027, 1, 5): _option_day([(1, 1.1, 0.8, 0.9), (0.9, 2.5, 0.4, 2.0)]),            # both: stop first
        date(2027, 1, 6): _option_day([(1, 1.1, 0.9, 1.0), (0.3, 0.4, 0.2, 0.3)]),            # gaps through the stop
        date(2027, 1, 7): _option_day([(1, 1.1, 0.9, 1.0), (1.0, 1.3, 0.9, 1.2), (1.2, 5, 0.1, 1.5)]),  # time exit
    }
    result = exits.exits(days, time(9, 30), take=2, stop=0.5, until=time(10, 30))
    assert [(t["multiple"], t["exit"]) for t in result["trades"]] == [(2, "take"), (0.5, "stop"), (0.3, "stop"), (1.2, "time")]
    assert result["exits"] == {"stop": 2, "take": 1, "time": 1} and result["multiples"]["mean"] == 1.0
    held = exits.exits(days, time(10, 0))
    assert [t["multiple"] for t in held["trades"]] == [2.0, 2.222, 1.0, 1.5] and held["exits"] == {"last bar": 4}


def test_exits_rejects_bad_levels_and_missing_sessions():
    days = {date(2027, 1, 4): _option_day([(1, 1, 1, 1)])}
    with pytest.raises(ValueError, match="multiples of the entry"):
        exits.exits(days, time(9, 30), take=0.5)
    with pytest.raises(ValueError, match="no session"):
        exits.exits(days, time(15, 0))


def _listed():
    """Puts and calls expiring Monday 11 January 2027, and puts expiring the day after."""
    flat = _option_day([(1, 1, 1, 1)])
    monday, tuesday = date(2027, 1, 11), date(2027, 1, 12)
    contracts = {"XYZ270111P00099000": {monday: flat}, "XYZ270111P00100000": {monday: flat},
                 "XYZ270111C00099000": {monday: flat}, "XYZ270111C00100000": {monday: flat},
                 "XYZ270112P00099000": {monday: flat, tuesday: flat},   # on Monday it has a day still to run
                 "XYZ270112P00097000": {tuesday: flat},
                 "XYZ270111P00099200": {date(2027, 1, 8): flat}}        # nothing traded on its expiry day
    # At 15:30 the underlying is at 100.2 on Monday and 98.1 on Tuesday.
    return contracts, {monday: _session([100, 100, 100.2, 100]), tuesday: _session([100, 100, 98.1, 98])}


def test_nearest_picks_each_sessions_expiring_contract_by_strike_distance():
    picked = exits.nearest(*_listed(), time(15, 30), "put", otm=1)   # one percent below: 99.2, then 97.1
    assert list(picked) == ["2027-01-11 XYZ270111P00099000", "2027-01-12 XYZ270112P00097000"]
    assert list(exits.nearest(*_listed(), time(15, 30), "call", otm=-1)) == ["2027-01-11 XYZ270111C00099000"]


def test_nearest_filters_on_how_the_underlying_has_traded():
    picked = exits.nearest(*_listed(), time(15, 30), "put", otm=1, when=["fromopen<=-1"])
    assert list(picked) == ["2027-01-12 XYZ270112P00097000"]


def test_nearest_takes_a_strike_just_past_the_end_of_those_on_file():
    # At the money is 100.2 on Monday. The highest put on file is 100, and no listed strike could be nearer.
    assert list(exits.nearest(*_listed(), time(15, 30), "put")) == [
        "2027-01-11 XYZ270111P00100000", "2027-01-12 XYZ270112P00099000"]


def test_nearest_skips_a_session_when_a_nearer_strike_may_exist_off_file():
    # Monday's puts are one apart and 2% out is 98.2, so a 98 put would be nearer than the 99 on file.
    assert list(exits.nearest(*_listed(), time(15, 30), "put", otm=2)) == ["2027-01-12 XYZ270112P00097000"]
    # The same inside a gap: with 97, 98 and 100 on file, 99.2 calls for a 99 that is missing.
    contracts, underlying = _listed()
    gap = {f"XYZ270111P{strike:05d}000": sessions for strike, sessions in (
        (97, contracts["XYZ270111P00099000"]), (98, contracts["XYZ270111P00099000"]), (100, contracts["XYZ270111P00100000"]))}
    with pytest.raises(ValueError, match="no session"):
        exits.nearest(gap, underlying, time(15, 30), "put", otm=1)
    with pytest.raises(ValueError, match="no session"):
        exits.nearest(*_listed(), time(15, 30), "put", otm=5)
    with pytest.raises(ValueError, match="OCC"):
        exits.nearest({"option.csv": {}}, {}, time(15, 30), "put", otm=1)


def test_cli_exits_picks_contracts_from_a_file_of_several(tmp_path, capsys):
    underlying = tmp_path / "underlying.csv"
    underlying.write_text("time,open,high,low,close\n2027-01-11T15:00,100,100,100,100\n2027-01-11T15:30,100,100,100,100\n")
    options = tmp_path / "options.json"
    options.write_text(json.dumps({"results": [
        {"occ_symbol": "XYZ   270111P00099000", "bars": [_quote("2027-01-11T15:30:00", "1") | {"close_price": "3"}]},
        {"occ_symbol": "XYZ   270111P00100000", "bars": [_quote("2027-01-11T15:30:00", "2")]}]}))
    args = ["exits", "--bars", str(options), "--at", "15:30"]
    assert cli.main(args + ["--underlying", str(underlying), "--kind", "put", "--otm", "1"]) == 0
    assert json.loads(capsys.readouterr().out)["trades"] == [
        {"date": "2027-01-11 XYZ270111P00099000", "entry": 1.0, "multiple": 3.0, "exit": "last bar", "exit_bar": "15:30"}]
    assert cli.main(args) == 0   # without an underlying, every contract in the file is a trade
    assert json.loads(capsys.readouterr().out)["multiples"]["n"] == 2
    mcp_server = pytest.importorskip("trader_helper.mcp_server")
    over_mcp = mcp_server.replay_exits(str(options), "15:30", underlying_file=str(underlying), kind="put", otm=1)
    assert [trade["date"] for trade in over_mcp["trades"]] == ["2027-01-11 XYZ270111P00099000"]


def test_cli_prob_chain_and_exits(tmp_path, capsys):
    assert cli.main(["prob", "--spot", "100", "--level", "105", "--days", "30", "--vol", "25"]) == 0
    assert json.loads(capsys.readouterr().out)["direction"] == "above"
    assert cli.main(["chain", "put", "--chain", str(_chain_file(tmp_path)), "--spot", "100", "--days", "30"]) == 0
    assert len(json.loads(capsys.readouterr().out)["contracts"]) == 5
    file = tmp_path / "option.csv"
    file.write_text("time,open,high,low,close\n2027-01-04T09:30,1,1.2,0.9,1.1\n2027-01-04T10:00,1.1,2.4,1,2.2\n")
    assert cli.main(["exits", "--bars", str(file), "--at", "09:30", "--take", "2"]) == 0
    assert json.loads(capsys.readouterr().out)["exits"] == {"take": 1}
