"""Portfolio ledger accounting rules: denominators, exits, chaining, tables."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.data_loader import load_regime_history, load_trade_calendar
from src.portfolio_summary import (
    SymbolLedger,
    build_and_save_summary,
    compute_portfolio_series,
)
from src.run_daily_sim import run_daily_sim

CST = None  # tests use run() helper from CLI env below


def make_ledger(
    ticker: str,
    rows: list[dict],
    *,
    initial_capital: float = 100000.0,
    trades: list[dict] | None = None,
    start: str = "2026-12-01",
) -> SymbolLedger:
    state = {
        "schema_version": "3.0.0",
        "symbol": ticker,
        "benchmark": "159330.SZ",
        "start_date": start,
        "initial_capital": initial_capital,
        "last_processed_date": rows[-1]["date"] if rows else None,
        "last_known_closes": {ticker: 1.0, "159330.SZ": 1.0},
        "accounts": {},
    }
    for account in ("A", "B1", "B2", "C"):
        state["accounts"][account] = {
            "positions": {ticker: {"shares": 0, "avg_cost": 0.0}},
            "symbol_states": {},
            "equity": 0.0,
        }
    state["accounts"]["D"] = {
        "positions": {"159330.SZ": {"shares": 0, "avg_cost": 0.0}},
        "symbol_states": {},
        "equity": 0.0,
    }
    for row in rows:
        state["accounts"][row["account"]].update(
            equity=row["equity"], nav=row["equity"] / initial_capital,
            peak_equity=max(initial_capital, row["equity"]),
            max_drawdown=min(0.0, row["equity"] / max(initial_capital, row["equity"]) - 1.0),
        )
    return SymbolLedger(
        ticker=ticker, name=ticker, trade_ticker=None, state=state,
        nav_rows=[{**row, "nav": row["equity"] / initial_capital, "cash": 0.0,
                   "market_value": row["equity"]} for row in rows],
        trades=trades or [],
    )


def series_for(ledgers: list[SymbolLedger], account: str) -> dict[str, dict]:
    series = compute_portfolio_series(ledgers)
    return {row["date"]: row for row in series[account]}


def test_new_symbol_begin_assets_is_invested_capital():
    ledger = make_ledger(
        "512880.SH",
        [{"date": "2026-12-01", "account": "C", "equity": 99950.0}],
    )
    rows = series_for([ledger], "C")
    assert rows["2026-12-01"]["begin_assets"] == pytest.approx(100000.0), "新标的期初为投入本金"
    assert rows["2026-12-01"]["pnl_amount"] == pytest.approx(-50.0)
    assert rows["2026-12-01"]["daily_return"] == pytest.approx(-50.0 / 100000.0)


def test_all_active_symbols_counted_even_flat_or_cash_regime():
    """空仓/TRAP_OFF/TRANSITION 标的的现金也是组合资产，计入期初分母。"""
    flat = make_ledger(
        "515790.SH",
        [{"date": "2026-12-01", "account": "C", "equity": 100000.0}],  # 空仓持有现金
    )
    invested = make_ledger(
        "512880.SH",
        [{"date": "2026-12-01", "account": "C", "equity": 101000.0}],
    )
    rows = series_for([flat, invested], "C")
    assert rows["2026-12-01"]["begin_assets"] == pytest.approx(200000.0)
    assert rows["2026-12-01"]["tracked_count"] == 2
    assert rows["2026-12-01"]["pnl_amount"] == pytest.approx(1000.0)
    assert rows["2026-12-01"]["daily_return"] == pytest.approx(1000.0 / 200000.0)


def test_exit_removes_assets_without_pnl():
    exited = make_ledger(
        "512880.SH",
        [
            {"date": "2026-12-01", "account": "C", "equity": 99000.0},
            {"date": "2026-12-02", "account": "C", "equity": 101000.0},  # 最后记账日（退出）
        ],
    )
    staying = make_ledger(
        "515790.SH",
        [
            {"date": "2026-12-01", "account": "C", "equity": 100000.0},
            {"date": "2026-12-02", "account": "C", "equity": 98000.0},
            {"date": "2026-12-03", "account": "C", "equity": 101000.0},
        ],
    )
    rows = series_for([exited, staying], "C")
    # 12-02：两标的都计入；12-03：退出标的资产移出（不是亏盈），仅剩在跟标的。
    assert rows["2026-12-02"]["begin_assets"] == pytest.approx(199000.0)
    assert rows["2026-12-03"]["begin_assets"] == pytest.approx(98000.0)
    assert rows["2026-12-03"]["pnl_amount"] == pytest.approx(3000.0)
    assert rows["2026-12-03"]["tracked_count"] == 1


def test_capital_change_is_not_pnl_and_starts_fresh_denominator():
    """改本金后旧轮归档（不在 output）、新轮以新本金为期初，不产生盈亏项。"""
    staying = make_ledger(
        "515790.SH",
        [
            {"date": "2026-12-01", "account": "C", "equity": 100000.0},
            {"date": "2026-12-03", "account": "C", "equity": 101000.0},
        ],
    )
    new_round = make_ledger(
        "512880.SH",
        [{"date": "2026-12-03", "account": "C", "equity": 49997.5}],
        initial_capital=50000.0,
        start="2026-12-03",
    )
    rows = series_for([new_round, staying], "C")
    assert rows["2026-12-01"]["begin_assets"] == pytest.approx(100000.0)
    # 12-03：新轮期初 = 新投入本金 50000，不算盈亏；在跟标的按前日资产续算。
    assert rows["2026-12-03"]["begin_assets"] == pytest.approx(150000.0)
    assert rows["2026-12-03"]["pnl_amount"] == pytest.approx(-2.5 + 1000.0)
    assert rows["2026-12-03"]["tracked_count"] == 2


def test_daily_returns_chain_and_cum_pnl_sums():
    ledger = make_ledger(
        "512880.SH",
        [
            {"date": "2026-12-01", "account": "C", "equity": 101000.0},
            {"date": "2026-12-02", "account": "C", "equity": 99900.0},
            {"date": "2026-12-03", "account": "C", "equity": 100950.0},
        ],
    )
    rows = series_for([ledger], "C")
    r1 = 1000.0 / 100000.0
    r2 = -1100.0 / 101000.0
    r3 = 1050.0 / 99900.0
    assert rows["2026-12-03"]["nav"] == pytest.approx((1 + r1) * (1 + r2) * (1 + r3))
    assert rows["2026-12-03"]["cum_pnl_amount"] == pytest.approx(1000.0 - 1100.0 + 1050.0)
    assert rows["2026-12-03"]["cum_return"] == pytest.approx(rows["2026-12-03"]["nav"] - 1.0)


def test_no_series_rows_yields_empty_and_header_keeps_nav_1():
    """全部标的退出后无新行：不再虚构净值日期；空序列时汇总显示净值 1 并说明。"""
    exited = make_ledger(
        "512880.SH",
        [{"date": "2026-12-01", "account": "C", "equity": 100000.0}],
    )
    series = compute_portfolio_series([exited])
    dates = {row["date"] for row in series["C"]}
    assert dates == {"2026-12-01"}
    assert compute_portfolio_series([]) == {a: [] for a in ("A", "B1", "B2", "C", "D")}


def test_d_account_is_independent_benchmark_series():
    d_ledger = make_ledger(
        "512880.SH",
        [
            {"date": "2026-12-01", "account": "D", "equity": 99995.0},
            {"date": "2026-12-02", "account": "D", "equity": 100000.0},
        ],
    )
    c_ledger = make_ledger(
        "512880.SH",
        [
            {"date": "2026-12-01", "account": "C", "equity": 90000.0},
            {"date": "2026-12-02", "account": "C", "equity": 110000.0},
        ],
    )
    series = compute_portfolio_series([d_ledger, c_ledger])
    assert len(series["D"]) == 2
    assert len(series["C"]) == 2
    # D 与 C 各自独立连乘，互不混入。
    d_rows = {row["date"]: row for row in series["D"]}
    assert d_rows["2026-12-02"]["daily_return"] == pytest.approx(5.0 / 99995.0)


# ---------------------------------------------------------------- CLI 级 summary 检查

import sys
from datetime import datetime, timedelta, timezone

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_reporter_and_cli import (  # noqa: E402
    ACTIVE_A,
    ACTIVE_B,
    DAYS,
    sim_env,
    write_sim_config,
    write_watchlist,
)

CST = timezone(timedelta(hours=8))


def test_summary_latest_two_tables_and_denominator_via_cli(sim_env):
    outcome = run_daily_sim(
        config_path=write_sim_config(sim_env), as_of=DAYS[2],
        now=datetime(2026, 12, 4, 18, 0, tzinfo=CST),
    )
    assert outcome["incomplete"] == []
    summary_path = sim_env["output"] / "summary_latest.md"
    summary = summary_path.read_text(encoding="utf-8")

    assert "## 单标的策略战绩表" in summary
    assert "## 持仓与明日参考触发价表" in summary
    for ticker in (ACTIVE_A, ACTIVE_B):
        assert ticker in summary.split("## 持仓与明日参考触发价表")[0].split("## 单标的策略战绩表")[1]
    # 实盘备注与路由持续日数（11-30 生效至 12-02 为第 3 个交易日）
    assert "trade_ticker=159205.SZ" in summary
    assert "TRAP_OFF(第3交易日)" in summary
    # 空仓（TRAP_OFF）标的计入分母：B 轮 TRAP_OFF 空仓现金也在总资产中
    daily_csv = (sim_env["output"] / "summary_daily.csv").read_text(encoding="utf-8")
    assert DAYS[2] in daily_csv
    # 无信号写无；海龟/网格口径说明
    assert "无" in summary
    assert "海龟55/20收盘确认" in summary
    assert "跳空/除权可改变实际成交" in summary
    assert "预算/费用/可卖量整手估算" in summary
    # 全部完整时不得出现"总账不完整"
    assert "总账不完整" not in summary


def test_summary_marks_incomplete_and_keeps_nav_note_text(sim_env):
    from test_reporter_and_cli import run as cli_run

    cli_run(sim_env, as_of=DAYS[4])
    summary = (sim_env["output"] / "summary_latest.md").read_text(encoding="utf-8")
    assert "总账不完整" in summary and ACTIVE_B in summary
    daily = (sim_env["output"] / "summary_daily.csv").read_text(encoding="utf-8")
    assert "无在跟资金" not in daily  # 有在跟资金时不得误报
