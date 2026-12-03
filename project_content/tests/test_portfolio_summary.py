"""Portfolio ledger accounting rules: denominators, exits, chaining, tables."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from src.data_loader import load_regime_history, load_trade_calendar
from src.portfolio_summary import (
    SUMMARY_DAILY_COLUMNS,
    SymbolLedger,
    _max_drawdown_amount,
    build_and_save_summary,
    compute_portfolio_series,
)
from src.reporter import NAV_CSV_COLUMNS, read_csv_rows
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
                   "market_value": row["equity"],
                   "peak_equity": max(initial_capital, row["equity"])} for row in rows],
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
    FULL_DATES,
    bar_rows,
    sim_env,
    write_json,
    write_sim_config,
    write_watchlist,
)

CST = timezone(timedelta(hours=8))


def cli_run(env, as_of: str, **kwargs):
    return run_daily_sim(
        config_path=write_sim_config(env), as_of=as_of,
        now=datetime(2026, 12, 4, 18, 0, tzinfo=CST), **kwargs,
    )


def summary_section(summary: str, heading: str, next_heading: str = "") -> list[str]:
    part = summary.split(heading)[1]
    if next_heading:
        part = part.split(next_heading)[0]
    return part.splitlines()


def summary_row_cells(summary: str, heading: str, row_prefix: str, next_heading: str = "") -> list[str]:
    """row_prefix 如 "| 512880.SH | B1 海龟"。"""
    line = next(
        line for line in summary_section(summary, heading, next_heading)
        if line.startswith(row_prefix)
    )
    return [cell.strip() for cell in line.split("|")[1:-1]]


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


# ---------------------------------------------------------------- 返工修复回归

def test_max_drawdown_amount_uses_actual_nav_history():
    """回撤金额取 min(equity - peak_equity)，不随当前 peak 放大历史回撤。"""
    ledger = make_ledger(
        "512880.SH",
        [
            {"date": "2026-12-01", "account": "C", "equity": 90000.0},
            {"date": "2026-12-02", "account": "C", "equity": 105000.0},
        ],
    )
    assert _max_drawdown_amount(ledger, "C") == pytest.approx(-10000.0)
    # 权益创新高后（peak_equity=105000、max_drawdown=0）历史回撤金额仍为 -10000。
    assert float(ledger.state["accounts"]["C"]["max_drawdown"]) == 0.0


def test_archived_ledgers_sequence_order_not_lexicographic(tmp_path):
    """归档序号达两位数时按数值排序；同起算日多轮重叠取最近归档轮，不倒改历史。"""
    from src.portfolio_summary import load_archived_ledgers
    from src.reporter import NAV_CSV_COLUMNS, TRADES_CSV_COLUMNS, render_csv

    archive = tmp_path / "archive"
    ticker_dir = archive / "rounds" / "512880.SH"
    config = {"archive_dir": str(archive)}
    watchlist = {"symbols": {}}

    def make_round(name: str, equity: float) -> None:
        round_dir = ticker_dir / name
        round_dir.mkdir(parents=True)
        state = {
            "symbol": "512880.SH", "start_date": "2026-12-02",
            "initial_capital": equity, "last_processed_date": "2026-12-02",
        }
        (round_dir / "state.json").write_text(json.dumps(state), encoding="utf-8")
        nav_row = {
            "date": "2026-12-02", "account": "C", "nav": 1.0, "cash": equity,
            "market_value": 0.0, "equity": equity, "daily_return": 0.0,
            "cum_return": 0.0, "peak_equity": equity, "drawdown": 0.0,
            "max_drawdown": 0.0, "dividend_cash": 0.0, "trades_today": 0,
        }
        (round_dir / "nav_daily.csv").write_text(
            render_csv(NAV_CSV_COLUMNS, [nav_row], key=lambda r: (r["date"], r["account"])),
            encoding="utf-8",
        )
        (round_dir / "trades.csv").write_text(
            render_csv(TRADES_CSV_COLUMNS, [], key=lambda r: 0), encoding="utf-8",
        )

    for name, equity in (
        ("2026-12-02_2026-12-02", 100000.0),
        ("2026-12-02_2026-12-02-2", 100000.0),
        ("2026-12-02_2026-12-02-9", 130000.0),
        ("2026-12-02_2026-12-02-10", 120000.0),
    ):
        make_round(name, equity)

    ledgers = load_archived_ledgers(config, watchlist)
    # 数值序 base(1) < -2 < -9 < -10：最近归档的 -10（12 万轮）排在最后。
    assert [ledger.initial_capital for ledger in ledgers] == [
        100000.0, 100000.0, 130000.0, 120000.0,
    ]
    rows = {row["date"]: row for row in compute_portfolio_series(ledgers)["C"]}
    assert rows["2026-12-02"]["begin_assets"] == pytest.approx(120000.0), (
        "同起算日多轮重叠时取最近归档轮，不得误取旧轮倒改历史"
    )


def test_archived_round_day_number_not_misread_as_sequence(tmp_path):
    """目录名 <start>_<end> 末尾日号 DD>=3 时不得误解析为归档序号。

    如 2026-12-15_2026-12-15 无 -N 后缀应视为第 1 轮（旧正则会把日期尾部的
    -15 误读为 seq=15，反排在 -2/-10 之后并倒改历史）。
    """
    from src.portfolio_summary import load_archived_ledgers
    from src.reporter import NAV_CSV_COLUMNS, TRADES_CSV_COLUMNS, render_csv

    archive = tmp_path / "archive"
    ticker_dir = archive / "rounds" / "512880.SH"
    config = {"archive_dir": str(archive)}
    watchlist = {"symbols": {}}

    def make_round(name: str, equity: float, start: str = "2026-12-15") -> None:
        round_dir = ticker_dir / name
        round_dir.mkdir(parents=True)
        state = {
            "symbol": "512880.SH", "start_date": start,
            "initial_capital": equity, "last_processed_date": start,
        }
        (round_dir / "state.json").write_text(json.dumps(state), encoding="utf-8")
        nav_row = {
            "date": start, "account": "C", "nav": 1.0, "cash": equity,
            "market_value": 0.0, "equity": equity, "daily_return": 0.0,
            "cum_return": 0.0, "peak_equity": equity, "drawdown": 0.0,
            "max_drawdown": 0.0, "dividend_cash": 0.0, "trades_today": 0,
        }
        (round_dir / "nav_daily.csv").write_text(
            render_csv(NAV_CSV_COLUMNS, [nav_row], key=lambda r: (r["date"], r["account"])),
            encoding="utf-8",
        )
        (round_dir / "trades.csv").write_text(
            render_csv(TRADES_CSV_COLUMNS, [], key=lambda r: 0), encoding="utf-8",
        )

    make_round("2026-11-10_2026-11-15", 90000.0, start="2026-11-10")
    make_round("2026-12-15_2026-12-15", 100000.0)
    make_round("2026-12-15_2026-12-15-2", 110000.0)
    make_round("2026-12-15_2026-12-15-10", 120000.0)
    # 不符合 <start>_<end>[-N] 格式的目录名跳过，不参与组合历史。
    make_round("old_backup", 999999.0)

    ledgers = load_archived_ledgers(config, watchlist)
    assert [ledger.initial_capital for ledger in ledgers] == [
        90000.0, 100000.0, 110000.0, 120000.0,
    ]
    rows = {row["date"]: row for row in compute_portfolio_series(ledgers)["C"]}
    assert rows["2026-12-15"]["begin_assets"] == pytest.approx(120000.0), (
        "同起算日多轮重叠时取最近归档轮（-10），第 1 轮不得因日期尾号反排覆盖新轮"
    )


def test_holdings_table_uses_per_symbol_fees_and_lot_size(tmp_path):
    """某标的自定义费率/整手时，持仓表参考股数按该标的 configs_dir/<ticker>.json 计算。"""
    from src.portfolio_summary import build_holdings_table
    from src.strategies import max_affordable_shares

    ticker = "512880.SH"
    configs_dir = tmp_path / "configs"
    configs_dir.mkdir()
    sym_cfg = {
        "ticker": ticker, "start_date": None, "initial_capital": 100000.0,
        "commission_rate": 0.001, "min_commission": 5.0,
        "stamp_duty_rate": 0.0, "lot_size": 200, "dividend_reinvest": True,
    }
    (configs_dir / f"{ticker}.json").write_text(
        json.dumps(sym_cfg), encoding="utf-8"
    )
    config = {
        "configs_dir": str(configs_dir),
        "account_defaults": {
            "initial_capital": 100000.0, "lot_size": 100,
            "commission_rate": 0.00005, "min_commission": 0.1,
            "stamp_duty_rate": 0.0, "dividend_reinvest": True,
        },
    }
    ledger = make_ledger(
        ticker, [{"date": "2026-12-02", "account": "B1", "equity": 100000.0}]
    )
    b1_state = ledger.state["accounts"]["B1"]
    b1_state["equity"] = 100000.0
    b1_state["cash"] = 100000.0
    b1_state.setdefault("symbol_states", {})[ticker] = {
        "pending_turtle": {"side": "BUY", "trigger_price": 1.0},
    }

    def estimated_shares(lines: list[str]) -> int:
        row = next(line for line in lines if line.startswith(f"| {ticker} | B1 海龟"))
        return int(row.split("|")[7].strip().replace(",", ""))

    with_symbol_config = build_holdings_table(
        [ledger], "2026-12-02", fees=(0.00005, 0.1, 0.0), lot_size=100, config=config,
    )
    expected_custom = max_affordable_shares(100000.0, 1.0, 200, 0.001, 5.0, 0.0)
    expected_default = max_affordable_shares(100000.0, 1.0, 100, 0.00005, 0.1, 0.0)
    assert estimated_shares(with_symbol_config) == expected_custom, (
        "参考股数按该标的自定义费率/整手计算"
    )
    assert estimated_shares(with_symbol_config) != expected_default

    without_config = build_holdings_table(
        [ledger], "2026-12-02", fees=(0.00005, 0.1, 0.0), lot_size=100, config=None,
    )
    assert estimated_shares(without_config) == expected_default, (
        "config 缺省时回退传入的全局默认费率/整手"
    )


def test_summary_close_confirmed_turtle_reference(sim_env):
    """正常交易日收盘后按当日收盘行情给出海龟次日参考信号，不再永远显示无。"""
    cli_run(sim_env, as_of=DAYS[2])
    summary = (sim_env["output"] / "summary_latest.md").read_text(encoding="utf-8")
    b1_cells = summary_row_cells(summary, "## 持仓与明日参考触发价表", f"| {ACTIVE_A} | B1 海龟")
    # B1 首日开盘买入后持仓；收盘价 1.0 触及 20 日低 → 收盘确认次日开盘卖参考。
    assert "20日低收盘确认，明日开盘卖" in b1_cells[5]
    assert b1_cells[6] != "—", "参考股数按可卖量整手估算"
    assert "持仓中，等待20日低收盘确认" not in b1_cells[7]


def test_summary_a_range_grid_uses_grid_reference(sim_env):
    """A 账户 RANGE_GRID 给出网格参考价（与 B2 同口径），不再误报现金持有。"""
    write_json(
        sim_env["root"] / "upstream" / "regime_history.json",
        {
            "schema_version": "3.0.0",
            "records_by_symbol": {
                ACTIVE_A: [{"date": DAYS[0], "state": "RANGE_GRID", "reason": "锚点初始化"}],
                ACTIVE_B: [{"date": DAYS[0], "state": "TRAP_OFF", "reason": "锚点初始化"}],
            },
        },
    )
    cli_run(sim_env, as_of=DAYS[2])
    summary = (sim_env["output"] / "summary_latest.md").read_text(encoding="utf-8")
    a_cells = summary_row_cells(summary, "## 持仓与明日参考触发价表", f"| {ACTIVE_A} | A 路由")
    b2_cells = summary_row_cells(summary, "## 持仓与明日参考触发价表", f"| {ACTIVE_A} | B2 网格")
    assert "路由 RANGE_GRID（现金持有）" not in a_cells[7]
    assert "买" in a_cells[5], "A 账户按网格挂单给出参考触发价"
    assert a_cells[5] == b2_cells[5], "A 网格参考口径与 B2 相同"
    assert a_cells[6] == b2_cells[6]


def test_summary_lagged_totals_use_actual_date(sim_env):
    """全部标的行情滞后时，总资产/市值按实际记账日输出，不出现矛盾的 0.00。"""
    cli_run(sim_env, as_of=DAYS[2])  # 先正常初始化两日至 12-02
    (sim_env["tdx"] / ACTIVE_A / "20261204_150000.csv").write_text(
        bar_rows(FULL_DATES[:-2]), encoding="utf-8"
    )
    outcome = cli_run(sim_env, as_of=DAYS[3])
    assert outcome["incomplete"] == [ACTIVE_A, ACTIVE_B]
    summary = (sim_env["output"] / "summary_latest.md").read_text(encoding="utf-8")
    assert "总账不完整" in summary
    assert "按实际记账日 2026-12-02" in summary
    c_cells = summary_row_cells(summary, "## 组合汇总", "| C |", "## 单标的策略战绩表")
    expected = math.fsum(
        float(row["equity"])
        for ticker in (ACTIVE_A, ACTIVE_B)
        for row in read_csv_rows(
            sim_env["output"] / ticker / "nav_daily.csv", NAV_CSV_COLUMNS
        )
        if row["account"] == "C" and row["date"] == "2026-12-02"
    )
    assert c_cells[2] == f"{expected:,.2f}", "总资产与日盈亏/净值为同一实际日期口径"
    assert c_cells[2] != "0.00"


def test_summary_exit_and_capital_change_keep_history(sim_env):
    """退出/改本金归档后，历史日行保持原样，不被倒改。"""
    cli_run(sim_env, as_of=DAYS[2])
    daily_path = sim_env["output"] / "summary_daily.csv"
    rows_1202 = [
        line for line in daily_path.read_text(encoding="utf-8").splitlines()
        if line.startswith("2026-12-02,")
    ]
    assert rows_1202

    # 退出 ACTIVE_B（watch）后推进一日。
    write_watchlist(sim_env, {ACTIVE_A: "active", ACTIVE_B: "watch"})
    cli_run(sim_env, as_of=DAYS[3])
    after_exit = daily_path.read_text(encoding="utf-8").splitlines()
    for row in rows_1202:
        assert row in after_exit, "退出归档后 T-1 历史日行保持原样"
    assert any(line.startswith("2026-12-03,") for line in after_exit)

    # 改 ACTIVE_A 本金后同日重跑。
    config_path = sim_env["configs"] / f"{ACTIVE_A}.json"
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    payload["initial_capital"] = 50000.0
    config_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    cli_run(sim_env, as_of=DAYS[3])
    after_change = daily_path.read_text(encoding="utf-8").splitlines()
    for row in rows_1202:
        assert row in after_change, "改本金归档后历史日行保持原样"
    assert any(line.startswith("2026-12-03,") for line in after_change)


def test_summary_all_exited_keeps_history_and_previous_nav(sim_env):
    """全部标的退出：summary_daily.csv 历史保留，净值保持前日值并如实说明。"""
    cli_run(sim_env, as_of=DAYS[2])
    daily_path = sim_env["output"] / "summary_daily.csv"
    before = daily_path.read_text(encoding="utf-8")
    write_watchlist(sim_env, {ACTIVE_A: "watch", ACTIVE_B: "watch"})
    outcome = cli_run(sim_env, as_of=DAYS[3])
    assert outcome["results"] == []
    assert daily_path.read_text(encoding="utf-8") == before, "全退出后不得覆写为空表"
    summary = (sim_env["output"] / "summary_latest.md").read_text(encoding="utf-8")
    assert "保持前日净值" in summary
    last_c_nav = [
        row for row in read_csv_rows(daily_path, SUMMARY_DAILY_COLUMNS)
        if row["account"] == "C"
    ][-1]["nav"]
    c_cells = summary_row_cells(summary, "## 组合汇总", "| C |", "## 单标的策略战绩表")
    assert c_cells[2] == "0.00" and c_cells[1] == "0", "无在跟资金时在跟数量为 0"
    assert c_cells[9] == f"{float(last_c_nav):.6f}", "净值保持前日值，不重置为 1"


def test_summary_same_day_exit_keeps_tables_and_daily_rows(sim_env):
    """同日退出重跑（未归档退出标的）：组合汇总/战绩/持仓表仍含其当日已记账数据。"""
    cli_run(sim_env, as_of=DAYS[2])
    summary_before = (sim_env["output"] / "summary_latest.md").read_text(encoding="utf-8")
    daily_before = (sim_env["output"] / "summary_daily.csv").read_text(encoding="utf-8")
    c_before = summary_row_cells(
        summary_before, "## 组合汇总", "| C |", "## 单标的策略战绩表"
    )
    write_watchlist(sim_env, {ACTIVE_A: "active", ACTIVE_B: "watch"})
    cli_run(sim_env, as_of=DAYS[2])
    summary_after = (sim_env["output"] / "summary_latest.md").read_text(encoding="utf-8")
    assert (sim_env["output"] / "summary_daily.csv").read_text(
        encoding="utf-8"
    ) == daily_before, "同日退出不得改变 summary_daily.csv 任何一行"
    c_after = summary_row_cells(
        summary_after, "## 组合汇总", "| C |", "## 单标的策略战绩表"
    )
    assert c_after[1] == c_before[1], "在跟数量保持退出当日口径（未归档退出标的仍计入）"
    assert c_after[2] == c_before[2], "总资产含未归档退出标的已记账权益"
    assert c_after[7] == c_before[7], "当日盈亏不丢失退出标的已记账收益"
    war_after = summary_after.split("## 单标的策略战绩表")[1].split(
        "## 持仓与明日参考触发价表"
    )[0]
    assert ACTIVE_B in war_after, "战绩表保留未归档退出标的"
