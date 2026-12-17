from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

import src.portfolio_summary as portfolio_summary
from src.engine import ACCOUNT_IDS

from src.data_loader import RegimeHistory
from src.portfolio_summary import (
    SymbolLedger, _turtle_reference, build_and_save_summary, build_holdings_table,
    build_performance_table, render_summary_latest,
)


def make_ledger() -> SymbolLedger:
    ticker = "512880.SH"
    accounts = {}
    for account in ("A", "B1", "B2", "C", "D"):
        accounts[account] = {
            "equity": 100000.0,
            "nav": 1.0,
            "max_drawdown": 0.0,
            "positions": {ticker: {"shares": 0, "avg_cost": 0.0}},
            "symbol_states": {},
        }
    state = {
        "start_date": "2026-12-01",
        "last_processed_date": "2026-12-03",
        "initial_capital": 100000.0,
        "last_known_closes": {ticker: 1.0},
        "accounts": accounts,
    }
    trades = []
    for account, count, fee in (
        ("A", 2, 0.15), ("B1", 1, 0.20), ("B2", 3, 0.30),
        ("C", 4, 0.40), ("D", 5, 0.50),
    ):
        for index in range(count):
            trades.append({
                "date": "2026-12-03",
                "account": account,
                "trade_id": index + 1,
                "commission": fee,
                "stamp_duty": 0.0,
            })
    return SymbolLedger(
        ticker=ticker,
        name="证券ETF",
        trade_ticker=None,
        state=state,
        nav_rows=[],
        trades=trades,
    )


def test_strategy_trade_counts_and_fees_are_split_and_exclude_c_d():
    ledger = make_ledger()
    history = RegimeHistory(
        schema_version="3.0.0",
        records_by_symbol={
            ledger.ticker: [{
                "date": "2026-12-01",
                "state": "TRANSITION",
                "reason": "test",
            }],
        },
    )
    lines = build_performance_table(
        [ledger],
        "2026-12-03",
        history=history,
        trading_dates=["2026-12-01", "2026-12-02", "2026-12-03"],
    )
    header = lines[3]
    row = lines[5]
    assert "A成交笔数" in header and "B1成交笔数" in header and "B2成交笔数" in header
    assert "累计成交" not in header and "累计手续费" not in header
    assert "| 2 | 1 | 3 |" in row
    assert "| 0.30 | 0.20 | 0.90 |" in row
    assert "C" not in header.split("今日成交")[0].split("最大回撤")[-1]
    assert "D" not in header


def test_new_symbol_initial_route_streak_is_one_trading_day():
    ledger = make_ledger()
    ledger.ticker = "518600.SH"
    history = RegimeHistory(
        schema_version="3.0.0",
        records_by_symbol={
            "518600.SH": [{
                "date": "2026-12-03",
                "state": "TRANSITION",
                "reason": "new symbol initial route",
            }],
        },
    )
    lines = build_performance_table(
        [ledger],
        "2026-12-03",
        history=history,
        trading_dates=["2026-12-03", "2026-12-04"],
    )
    assert "TRANSITION(第1交易日)" in lines[5]


def test_turtle_reference_always_shows_both_channels_and_unconfirmed_status():
    ticker = "512880.SH"
    dates = pd.bdate_range(end="2026-12-03", periods=70).strftime("%Y-%m-%d").tolist()
    closes = [1.0] * len(dates)
    closes[-30] = 1.02
    closes[-5] = 0.98
    closes[-1] = 1.0
    bars = pd.DataFrame({
        "date": dates,
        "open": closes,
        "high": [value + 0.005 for value in closes],
        "low": [value - 0.005 for value in closes],
        "close": closes,
    })
    bundle = SimpleNamespace(
        bars={ticker: bars},
        splits={ticker: []},
        dividends={ticker: {}},
        config={
            "strategies": {
                "turtle": {"entry_lookback": 55, "exit_lookback": 20},
                "grid": {"atr_window": 20},
            },
        },
    )
    ledger = make_ledger()
    trigger, estimate, note = _turtle_reference(
        ledger,
        "B1",
        (0.00005, 0.1, 0.0),
        100,
        bundle,
    )
    assert "55日突破" in trigger
    assert "20日退出" in trigger
    assert "距现价" in trigger
    assert "55日突破未确认" in note
    assert "20日退出未确认" in note


def test_turtle_reference_and_holdings_note_follow_configured_windows():
    ticker = "512880.SH"
    dates = pd.bdate_range(end="2026-12-03", periods=70).strftime("%Y-%m-%d").tolist()
    closes = [1.0] * len(dates)
    closes[-30] = 1.02
    closes[-5] = 0.98
    bars = pd.DataFrame({
        "date": dates,
        "open": closes,
        "high": [value + 0.005 for value in closes],
        "low": [value - 0.005 for value in closes],
        "close": closes,
    })
    bundle = SimpleNamespace(
        bars={ticker: bars},
        splits={ticker: []},
        dividends={ticker: {}},
        config={
            "strategies": {
                "turtle": {"entry_lookback": 20, "exit_lookback": 10},
                "grid": {"atr_window": 20},
            },
        },
    )
    ledger = make_ledger()
    trigger, _estimate, note = _turtle_reference(
        ledger, "B1", (0.00005, 0.1, 0.0), 100, bundle,
    )
    assert "20日突破" in trigger and "10日退出" in trigger
    assert "55日突破" not in trigger and "20日退出" not in trigger
    assert "20日突破已确认" in note and "10日退出未确认" in note

    holdings = build_holdings_table(
        [], "2026-12-03", fees=(0.00005, 0.1, 0.0), lot_size=100,
        config={"strategies": {"turtle": {"entry_lookback": 20, "exit_lookback": 10}}},
    )
    assert "注：海龟20/10收盘确认、次日开盘执行；" in holdings[3]
    legacy = build_holdings_table(
        [], "2026-12-03", fees=(0.00005, 0.1, 0.0), lot_size=100,
        config={"strategies": {"turtle": {"entry_lookback": 55, "exit_lookback": 20}}},
    )
    assert legacy[3] == (
        "注：海龟55/20收盘确认、次日开盘执行；网格挂单按实际开盘撮合；"
        "跳空/除权可改变实际成交。未初始化网格等待实际开盘；无信号写无。"
    )



def install_summary_test_context(monkeypatch, tmp_path):
    ticker = "512880.SH"
    dates = ["2026-12-01", "2026-12-02", "2026-12-03"]
    equity_by_date = {
        dates[0]: 80000.0,
        dates[1]: 100000.0,
        dates[2]: 99000.0,
    }
    current = {"target": dates[0]}
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    config = {
        "output_dir": str(output_dir),
        "account_defaults": {
            "commission_rate": 0.00005,
            "min_commission": 0.1,
            "stamp_duty_rate": 0.0005,
            "lot_size": 100,
        },
        "upstream_paths": {
            "regime_history_file": str(tmp_path / "regime_history.json"),
            "trade_calendar_dir": str(tmp_path / "calendar"),
        },
    }
    watchlist = {"active": [ticker], "symbols": {ticker: {"name": "证券ETF"}}}

    def make_current_ledger(_config, _watchlist):
        target = current["target"]
        nav_rows = [
            {
                "date": day,
                "account": account,
                "equity": str(equity),
                "market_value": "0",
            }
            for account in ACCOUNT_IDS
            for day, equity in equity_by_date.items()
            if day <= target
        ]
        state = {
            "start_date": dates[0],
            "last_processed_date": target,
            "initial_capital": 100000.0,
            "accounts": {},
        }
        return [SymbolLedger(
            ticker=ticker,
            name="证券ETF",
            trade_ticker=None,
            state=state,
            nav_rows=nav_rows,
            trades=[],
        )]

    monkeypatch.setattr(portfolio_summary, "load_symbol_ledgers", make_current_ledger)
    monkeypatch.setattr(portfolio_summary, "load_regime_history", lambda _path: None)
    monkeypatch.setattr(portfolio_summary, "load_trade_calendar_from_config", lambda _config: [])
    monkeypatch.setattr(portfolio_summary, "_index_account_rows", lambda _ledgers, _account: {})
    monkeypatch.setattr(portfolio_summary, "_buy_stats", lambda _ledgers, _date: {})
    monkeypatch.setattr(portfolio_summary, "build_performance_table", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(portfolio_summary, "build_holdings_table", lambda *_args, **_kwargs: [])
    return config, watchlist, current, dates, output_dir


def test_portfolio_max_drawdown_uses_real_peak_after_rebound(monkeypatch, tmp_path):
    config, watchlist, current, dates, output_dir = install_summary_test_context(monkeypatch, tmp_path)

    for day in dates:
        current["target"] = day
        build_and_save_summary(config, watchlist, day)

    rows = portfolio_summary.read_csv_rows(
        output_dir / "summary_daily.csv", portfolio_summary.SUMMARY_DAILY_COLUMNS,
    )
    last_rows = [row for row in rows if row["date"] == dates[-1]]
    assert len(last_rows) == len(ACCOUNT_IDS)
    assert {float(row["nav"]) for row in last_rows} == {0.99}
    assert all(float(row["max_drawdown"]) == pytest.approx(-0.2) for row in last_rows)


def test_summary_append_guard_and_render_only_leave_daily_csv_unchanged(monkeypatch, tmp_path):
    config, watchlist, current, dates, output_dir = install_summary_test_context(monkeypatch, tmp_path)
    for day in dates:
        current["target"] = day
        build_and_save_summary(config, watchlist, day)

    csv_path = output_dir / "summary_daily.csv"
    before = csv_path.read_bytes()
    original_loader = portfolio_summary.load_symbol_ledgers
    monkeypatch.setattr(
        portfolio_summary, "load_symbol_ledgers",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("duplicate guard must run first")),
    )
    with pytest.raises(ValueError, match="已封存至 2026-12-03"):
        build_and_save_summary(config, watchlist, dates[-1])
    assert csv_path.read_bytes() == before
    monkeypatch.setattr(portfolio_summary, "load_symbol_ledgers", original_loader)

    report_path = output_dir / "summary_latest.md"
    report_path.write_text("stale report\n", encoding="utf-8")
    result = render_summary_latest(config, watchlist, now=None)
    assert result["target"] == dates[-1]
    assert csv_path.read_bytes() == before
    assert "目标交易日 2026-12-03" in report_path.read_text(encoding="utf-8")
    assert "stale report" not in report_path.read_text(encoding="utf-8")
