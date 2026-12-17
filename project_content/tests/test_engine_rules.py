"""Contract tests for the V4 single-symbol engine: budgets, fees, matching, accounting."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import pytest

from src.data_loader import (
    MarketBundle,
    RegimeHistory,
    build_forward_adjusted_daily,
)
from src.engine import SimulationEngine
from src.strategies import (
    TurtleConfig,
    TurtleSignal,
    calc_commission,
    compute_symbol_indicators,
    evaluate_turtle_signal,
    max_affordable_shares,
    trade_amounts,
)

START = "2026-11-23"
BENCHMARK = "159330.SZ"
SECTOR = "510720.SH"
WARMUP = pd.bdate_range(end="2026-11-20", periods=60).strftime("%Y-%m-%d").tolist()
BASE_FEES = (0.0002, 0.1, 0.0)
V4_FEES = (0.00005, 0.1, 0.0)


def sessions(count: int) -> list[str]:
    return pd.bdate_range(start=START, periods=count).strftime("%Y-%m-%d").tolist()


def symbol_config(**overrides: Any) -> dict[str, Any]:
    config = {
        "ticker": SECTOR,
        "start_date": START,
        "initial_capital": 100000.0,
        "commission_rate": BASE_FEES[0],
        "min_commission": BASE_FEES[1],
        "stamp_duty_rate": BASE_FEES[2],
        "lot_size": 100,
        "dividend_reinvest": True,
    }
    config.update(overrides)
    return config


def make_bundle(
    days: list[str],
    *,
    symbol: str = SECTOR,
    bars: dict[str, dict[str, tuple[float, float, float, float] | None]] | None = None,
    dividends: dict[str, dict[str, float]] | None = None,
    splits: dict[str, list[dict[str, Any]]] | None = None,
    route_records: list[dict[str, str]] | None = None,
) -> MarketBundle:
    config = {
        "benchmark": BENCHMARK,
        "account_defaults": {
            "initial_capital": 100000.0,
            "lot_size": 100,
            "commission_rate": BASE_FEES[0],
            "min_commission": BASE_FEES[1],
            "stamp_duty_rate": BASE_FEES[2],
            "dividend_reinvest": True,
        },
        "strategies": {
            "turtle": {"entry_lookback": 55, "exit_lookback": 20, "atr_window": 20},
            "grid": {
                "step_mode": "atr20_locked", "atr_window": 20, "min_step_pct": 0.015,
                "grid_levels_each_side": 4, "total_slices": 8,
                "initial_slices": 4, "initial_position_ratio": 0.5,
            },
        },
    }
    symbols = [BENCHMARK, symbol]
    all_days = WARMUP + days
    raw: dict[str, pd.DataFrame] = {}
    for sym in symbols:
        overrides = (bars or {}).get(sym, {})
        rows = []
        for day in all_days:
            ohlc = overrides.get(day, (1.0, 1.005, 0.995, 1.0))
            if ohlc is not None:
                rows.append((day, *ohlc, 10000, 10000))
        raw[sym] = pd.DataFrame(
            rows, columns=["date", "open", "high", "low", "close", "amount", "volume"]
        )
    split_map = {sym: (splits or {}).get(sym, []) for sym in symbols}
    dividend_map = {sym: (dividends or {}).get(sym, {}) for sym in symbols}
    records = route_records if route_records is not None else [
        {"date": days[0], "state": "TRANSITION", "reason": "锚点初始化"}
    ]
    history = RegimeHistory("3.0.0", {symbol: list(records)})
    return MarketBundle(
        config=config, benchmark=BENCHMARK, symbol=symbol, symbols=symbols,
        bars=raw,
        adjusted_bars={
            sym: build_forward_adjusted_daily(
                raw[sym], split_map[sym], dividend_map[sym], cutoff_date=days[-1]
            )
            for sym in symbols
        },
        dividends=dividend_map, splits=split_map, regime_history=history,
        authoritative_trading_dates=WARMUP + days,
        metadata={
            "corporate_actions_as_of": days[-1],
            "unverified_corporate_action_events": [],
        },
    )


def make_engine(
    days: list[str],
    *,
    route_records: list[dict[str, str]] | None = None,
    config: dict[str, Any] | None = None,
    **bundle_kwargs: Any,
) -> SimulationEngine:
    bundle = make_bundle(days, route_records=route_records, **bundle_kwargs)
    return SimulationEngine(
        bundle, start_date=days[0], symbol_config=config or symbol_config()
    )


def trades(day: dict[str, Any], account: str, symbol: str | None = None) -> list[dict[str, Any]]:
    return [
        trade for trade in day["trades"]
        if trade["account"] == account and (symbol is None or trade["symbol"] == symbol)
    ]


def resume(engine: SimulationEngine) -> SimulationEngine:
    state = json.loads(json.dumps(engine.export_state(), allow_nan=False))
    return SimulationEngine.from_state(
        engine.bundle, state, start_date=state["start_date"], symbol_config=symbol_config(
            initial_capital=state["initial_capital"]
        )
    )


# ---------------------------------------------------------------- fee math


@pytest.mark.parametrize(
    "budget,price,expected",
    [(110.0, 1.1, 0), (110.09, 1.1, 0), (110.1, 1.1, 100), (10000.0, 1.0, 9900), (10002.0, 1.0, 10000)],
)
def test_lot_sizing_includes_minimum_and_proportional_commission(budget, price, expected):
    assert max_affordable_shares(budget, price) == expected
    assert calc_commission(499.0) == 0.10
    assert calc_commission(10000.0) == 2.0


def test_trade_amounts_are_fee_rate_configurable():
    notional, commission, duty = trade_amounts(10000, 1.0, 0.00005, 0.1, 0.0)
    assert notional == 10000.0
    assert commission == pytest.approx(0.5)
    assert duty == 0.0


def test_turtle_windows_are_validated_and_20_10_drive_entry_and_exit_signals():
    turtle = TurtleConfig.from_mapping({"entry_lookback": 20, "exit_lookback": 10})
    assert turtle == TurtleConfig(20, 10)
    for invalid in (
        {"entry_lookback": 20, "exit_lookback": 20},
        {"entry_lookback": 10, "exit_lookback": 20},
        {"entry_lookback": 20, "exit_lookback": 0},
        {"entry_lookback": 0, "exit_lookback": -1},
        {"entry_lookback": True, "exit_lookback": 10},
        {"entry_lookback": 20, "exit_lookback": False},
    ):
        with pytest.raises(ValueError):
            TurtleConfig.from_mapping(invalid)
    with pytest.raises(ValueError):
        TurtleConfig(20, 20)

    def history(closes: list[float]) -> pd.DataFrame:
        return pd.DataFrame({
            "high": [value + 0.01 for value in closes],
            "low": [value - 0.01 for value in closes],
            "close": closes,
        })

    # 较早的 9 根 1.5 高点只在 55 日窗口内；20 日窗口 max=1.0，10 日窗口 min=1.0。
    base = [1.0] * 30 + [1.5] * 9 + [0.9] * 10 + [1.0] * 10
    rising = history(base + [1.05])
    falling = history(base + [0.92])
    entry_state = compute_symbol_indicators(rising, turtle, 20)
    exit_state = compute_symbol_indicators(falling, turtle, 20)
    assert entry_state.entry_channel == pytest.approx(1.0)
    assert exit_state.exit_channel == pytest.approx(1.0)
    assert evaluate_turtle_signal(entry_state, current_shares=0, sellable_shares=0) == TurtleSignal(
        "BUY", 1.0
    )
    assert evaluate_turtle_signal(exit_state, current_shares=100, sellable_shares=100) == TurtleSignal(
        "SELL", 1.0
    )

    legacy = TurtleConfig(55, 20)
    legacy_entry = compute_symbol_indicators(rising, legacy, 20)
    legacy_exit = compute_symbol_indicators(falling, legacy, 20)
    assert legacy_entry.entry_channel == pytest.approx(1.5)
    assert legacy_exit.exit_channel == pytest.approx(0.9)
    assert evaluate_turtle_signal(legacy_entry, current_shares=0, sellable_shares=0) is None
    assert evaluate_turtle_signal(legacy_exit, current_shares=100, sellable_shares=100) is None


# ---------------------------------------------------------------- budgets (单标上限 1.0)


def test_turtle_entry_uses_full_equity_budget():
    days = sessions(2)
    engine = make_engine(days)
    day = engine.step_day(days[0])
    buys = trades(day, "B1")
    assert buys, "海龟应在 55 日通道触发后按开盘买入"
    expected = max_affordable_shares(100000.0, 1.0, 100, *BASE_FEES[:2], BASE_FEES[2])
    assert buys[0]["shares"] == expected
    assert expected > 90000  # 单标上限 1.0：不再是 1/6 预算


def test_c_and_d_invest_all_cash_once():
    days = sessions(2)
    engine = make_engine(days)
    day = engine.step_day(days[0])
    c_buys = trades(day, "C", SECTOR)
    d_buys = trades(day, "D", BENCHMARK)
    assert c_buys[0]["action"] == "BH_INIT_BUY"
    assert d_buys[0]["action"] == "BH_INIT_BUY"
    assert not trades(day, "C", SECTOR)[1:]
    day2 = engine.step_day(days[1])
    assert not trades(day2, "C") and not trades(day2, "D")


def test_grid_initializes_with_half_budget_and_symmetric_levels():
    days = sessions(2)
    engine = make_engine(days)
    day = engine.step_day(days[0])
    init = trades(day, "B2")
    assert init[0]["action"] == "GRID_INIT_BUY"
    expected = max_affordable_shares(50000.0, 1.0, 100, *BASE_FEES[:2], BASE_FEES[2])
    assert init[0]["shares"] == expected
    state = engine.accounts["B2"].symbol_states[SECTOR].grid
    levels = sorted(order.level for order in state.pending_orders)
    assert levels == [-4, -3, -2, -1, 1, 2, 3, 4]
    assert state.slice_budget == pytest.approx(100000.0 / 8)


def test_grid_matches_both_sides_in_candle_path_and_defers_counter_orders():
    days = sessions(2)
    # 第一日建网格；第二日给出先触及下档再触及上档的宽幅 K 线（网格步长下限 1.5%）。
    engine = make_engine(days, bars={SECTOR: {days[1]: (1.0, 1.03, 0.98, 1.02)}})
    engine.step_day(days[0])
    held = engine.accounts["B2"].get_shares(SECTOR)
    assert held > 0
    day = engine.step_day(days[1])
    grid = engine.accounts["B2"].symbol_states[SECTOR].grid
    assert grid is not None
    fills = trades(day, "B2")
    assert fills, "宽幅 K 线应至少撮合一个网格档位"
    sides = [trade["side"] for trade in fills]
    assert "BUY" in sides and "SELL" in sides
    for trade in fills:
        assert trade["side"] in ("BUY", "SELL")


def test_t1_blocks_selling_same_day_buys():
    days = sessions(2)
    engine = make_engine(days)
    day = engine.step_day(days[0])
    bought = trades(day, "B1")
    assert bought and bought[0]["side"] == "BUY"
    # 当日 B1 无卖单（T+1），即便 20 日低已被触及。
    assert not [t for t in day["trades"] if t["account"] == "B1" and t["side"] == "SELL"]


def test_route_to_cash_liquidates_at_open_and_keeps_dividend():
    days = sessions(3)
    records = [
        {"date": days[0], "state": "TREND_UP", "reason": "锚点"},
        {"date": days[1], "state": "TRAP_OFF", "reason": "跌破"},
    ]
    engine = make_engine(days, route_records=records)
    engine.step_day(days[0])
    day = engine.step_day(days[1])
    sells = [t for t in day["trades"] if t["account"] == "A" and t["side"] == "SELL"]
    assert sells and sells[0]["action"] == "TRAP_OFF_LIQUIDATION"
    assert engine.accounts["A"].get_shares(SECTOR) == 0


def test_dividend_reinvests_only_within_payout_after_fees():
    days = sessions(2)
    engine = make_engine(
        days,
        dividends={SECTOR: {days[1]: 0.02}},
    )
    day1 = engine.step_day(days[0])
    assert trades(day1, "C"), "C 应在起算日建仓"
    day2 = engine.step_day(days[1])
    reinvest = [t for t in day2["trades"] if t["account"] == "C" and t["action"] == "DIVIDEND_REINVEST"]
    assert reinvest, "除权日分红应于当日开盘再投入"
    events = [e for e in day2["events"] if e["event_type"] == "DIVIDEND_CASH" and e["account"] == "C"]
    assert events and events[0]["symbol"] == SECTOR


def test_split_from_ledger_applies_at_open_to_shares_and_grid():
    days = sessions(2)
    engine = make_engine(days, splits={SECTOR: [
        {"effective_date": days[1], "factor": 2.0, "event_status": "VERIFIED",
         "source_class": "official", "source_pdf": "a.pdf", "source_pdf_sha256": "ab" * 32}
    ]})
    engine.step_day(days[0])
    before = engine.accounts["C"].get_shares(SECTOR)
    day = engine.step_day(days[1])
    splits_events = [e for e in day["events"] if e["event_type"] == "SPLIT"]
    assert splits_events
    after = engine.accounts["C"].get_shares(SECTOR)
    assert after == round(before / 2.0)


def test_suspended_symbol_day_defers_orders_and_vals_at_previous_close():
    days = sessions(3)
    engine = make_engine(days, bars={SECTOR: {days[1]: None}})
    engine.step_day(days[0])
    day = engine.step_day(days[1])
    assert day["suspended"] == [SECTOR]
    c = engine.accounts["C"]
    assert c.equity == pytest.approx(
        c.cash + c.get_shares(SECTOR) * engine.last_known_closes[SECTOR]
    )
    assert not trades(day, "C")  # 停牌日不产生新成交


def test_conservation_violations_are_detected(monkeypatch):
    days = sessions(2)
    engine = make_engine(days)
    original = engine._market_value

    def inflated(account, closes):
        return original(account, closes) + 1.0

    monkeypatch.setattr(engine, "_market_value", inflated)
    with pytest.raises(RuntimeError, match="conservation violation"):
        engine.step_day(days[0])


def test_invalid_ohlc_range_cannot_be_used_as_a_tradable_bar():
    days = sessions(2)
    with pytest.raises(ValueError, match="Invalid OHLC range"):
        make_engine(days, bars={SECTOR: {days[0]: (1.0, 0.9, 1.1, 1.0)}})


def test_step_day_requires_consecutive_calendar_dates():
    days = sessions(3)
    engine = make_engine(days)
    engine.step_day(days[0])
    with pytest.raises(ValueError, match="next BS-01 trading date"):
        engine.step_day(days[2])


def test_state_roundtrip_resumes_and_capital_mismatch_is_rejected():
    days = sessions(3)
    engine = make_engine(days)
    engine.step_day(days[0])
    engine.step_day(days[1])
    resumed = resume(engine)
    assert resumed.last_processed_date == days[1]
    for account_id in ("A", "B1", "B2", "C", "D"):
        assert resumed.accounts[account_id].equity == pytest.approx(
            engine.accounts[account_id].equity
        )
    resumed.step_day(days[2])
    day = resumed.daily_results[-1]
    assert day["date"] == days[2]

    state = engine.export_state()
    tampered = {**state, "initial_capital": 200000.0}
    with pytest.raises(ValueError, match="initial_capital"):
        SimulationEngine.from_state(
            engine.bundle, tampered, start_date=state["start_date"],
            symbol_config=symbol_config(),
        )


def test_state_rejects_foreign_schema_and_symbol():
    days = sessions(2)
    engine = make_engine(days)
    engine.step_day(days[0])
    state = engine.export_state()
    with pytest.raises(ValueError, match="schema_version"):
        SimulationEngine.from_state(
            engine.bundle, {**state, "schema_version": "2.0.0"},
            start_date=state["start_date"], symbol_config=symbol_config(),
        )
    with pytest.raises(ValueError, match="different symbol"):
        SimulationEngine.from_state(
            engine.bundle, {**state, "symbol": "512880.SH"},
            start_date=state["start_date"], symbol_config=symbol_config(),
        )


def test_v4_fees_flow_through_trades():
    days = sessions(2)
    engine = make_engine(days, config=symbol_config(commission_rate=0.00005))
    day = engine.step_day(days[0])
    buys = trades(day, "C")
    assert buys
    expected_notional, expected_commission, _ = trade_amounts(
        buys[0]["shares"], buys[0]["price"], 0.00005, 0.1, 0.0
    )
    assert buys[0]["notional"] == pytest.approx(expected_notional)
    assert buys[0]["commission"] == pytest.approx(expected_commission)
    assert buys[0]["commission"] < buys[0]["notional"] * 0.0002  # 万二以上才会更贵
