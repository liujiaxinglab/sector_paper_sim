"""End-to-end CLI tests on a synthetic environment: rounds, gates, archive, summary."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

import pandas as pd
import pytest

from src.reporter import _atomic_write_text, render_csv
from src.run_daily_sim import run_daily_sim

CST = timezone(timedelta(hours=8))
WARMUP_END = "2026-11-27"
DAYS = ["2026-11-30", "2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04"]
BENCHMARK = "159330.SZ"
ACTIVE_A = "512880.SH"
ACTIVE_B = "515790.SH"
CAL_END = "2026-12-31"
FULL_DATES = [
    *(pd.bdate_range(end=WARMUP_END, periods=60).strftime("%Y-%m-%d").tolist()), *DAYS
]


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def bar_rows(dates: list[str]) -> str:
    lines = ["date,open,high,low,close,amount,volume"]
    for day in dates:
        lines.append(f"{day},1.0,1.005,0.995,1.0,10000,10000")
    return "\n".join(lines) + "\n"


@pytest.fixture
def sim_env(tmp_path: Path) -> dict[str, Path]:
    env = {
        "root": tmp_path,
        "tdx": tmp_path / "upstream" / "tdx",
        "cal": tmp_path / "upstream" / "cal",
        "configs": tmp_path / "runtime" / "configs",
        "output": tmp_path / "runtime" / "output",
        "archive": tmp_path / "runtime" / "archive",
    }
    for name in (BENCHMARK, ACTIVE_A):
        (env["tdx"] / name).mkdir(parents=True, exist_ok=True)
        (env["tdx"] / name / "20261204_150000.csv").write_text(
            bar_rows(FULL_DATES), encoding="utf-8"
        )
    # 515790 行情只到 12-02，用于缺数据停止记账场景。
    (env["tdx"] / ACTIVE_B).mkdir(parents=True, exist_ok=True)
    (env["tdx"] / ACTIVE_B / "20261204_150000.csv").write_text(
        bar_rows(FULL_DATES[:-2]), encoding="utf-8"
    )
    env["cal"].mkdir(parents=True, exist_ok=True)
    cal_start = pd.bdate_range(end=WARMUP_END, periods=60)[0]
    calendar_dates = pd.date_range(start=cal_start, end=CAL_END).strftime("%Y-%m-%d").tolist()
    bdays = set(pd.bdate_range(start=cal_start, end=CAL_END).strftime("%Y-%m-%d"))
    lines = ["calendar_date,is_trading_day"]
    for day in calendar_dates:
        lines.append(f"{day},{1 if day in bdays else 0}")
    (env["cal"] / "20261204_120000.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")

    write_json(
        tmp_path / "upstream" / "ledger.json",
        {
            "schema_version": "2.0.0",
            "as_of": CAL_END,
            "cash_dividends_by_symbol": {sym: [] for sym in (BENCHMARK, ACTIVE_A, ACTIVE_B)},
            "splits_by_symbol": {sym: [] for sym in (BENCHMARK, ACTIVE_A, ACTIVE_B)},
        },
    )
    write_json(
        tmp_path / "upstream" / "regime_history.json",
        {
            "schema_version": "3.0.0",
            "records_by_symbol": {
                ACTIVE_A: [{"date": DAYS[0], "state": "TRANSITION", "reason": "锚点初始化"}],
                ACTIVE_B: [{"date": DAYS[0], "state": "TRAP_OFF", "reason": "锚点初始化"}],
            },
        },
    )
    env["watchlist"] = tmp_path / "upstream" / "watchlist.json"
    write_watchlist(env, {})
    return env


def write_watchlist(env: dict[str, Path], statuses: dict[str, str]) -> None:
    write_json(
        env["watchlist"],
        {
            "benchmark": BENCHMARK,
            "universe": [
                {"symbol": BENCHMARK, "name": "沪深300ETF", "role": "benchmark", "status": "watch"},
                {"symbol": ACTIVE_A, "name": "证券ETF", "role": "sector",
                 "status": statuses.get(ACTIVE_A, "active")},
                {"symbol": ACTIVE_B, "name": "光伏ETF", "role": "sector",
                 "status": statuses.get(ACTIVE_B, "active"), "trade_ticker": "159205.SZ"},
            ],
        },
    )


def write_sim_config(env: dict[str, Path]) -> Path:
    config_path = env["root"] / "sim_config.json"
    write_json(
        config_path,
        {
            "project_name": "sector_paper_sim",
            "benchmark": BENCHMARK,
            "configs_dir": str(env["configs"]),
            "output_dir": str(env["output"]),
            "archive_dir": str(env["archive"]),
            "upstream_paths": {
                "tdx_daily_dir": str(env["tdx"]),
                "trade_calendar_dir": str(env["cal"]),
                "corporate_actions_ledger_file": str(env["root"] / "upstream" / "ledger.json"),
                "regime_history_file": str(env["root"] / "upstream" / "regime_history.json"),
                "watchlist_file": str(env["watchlist"]),
            },
            "account_defaults": {
                "initial_capital": 100000.0,
                "lot_size": 100,
                "commission_rate": 0.00005,
                "min_commission": 0.1,
                "stamp_duty_rate": 0.0,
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
        },
    )
    return config_path


def run(env: dict[str, Path], as_of: str, **kwargs):
    return run_daily_sim(
        config_path=write_sim_config(env), as_of=as_of,
        now=datetime(2026, 12, 4, 18, 0, tzinfo=CST), **kwargs,
    )


def archived_rounds(env: dict[str, Path], ticker: str) -> list[Path]:
    rounds_dir = env["archive"] / "rounds" / ticker
    return sorted(rounds_dir.iterdir()) if rounds_dir.is_dir() else []


def snapshot(output: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(output)): path.read_bytes()
        for path in sorted(output.rglob("*")) if path.is_file()
    }


def test_cli_initializes_rounds_and_writes_back_start_date(sim_env):
    outcome = run(sim_env, as_of=DAYS[2])
    assert outcome["target"] == DAYS[2]
    assert outcome["incomplete"] == []  # 515790 行情到 12-02，起算日取首个有数据交易日
    for ticker in (ACTIVE_A, ACTIVE_B):
        symbol_dir = sim_env["output"] / ticker
        state = json.loads((symbol_dir / "state.json").read_text(encoding="utf-8"))
        assert state["start_date"] == DAYS[2]
        assert state["initial_capital"] == 100000.0
        assert state["last_processed_date"] == DAYS[2]
        symbol_config = json.loads(
            (sim_env["configs"] / f"{ticker}.json").read_text(encoding="utf-8")
        )
        assert symbol_config["start_date"] == DAYS[2], "null 起算日应回写首轮目标交易日"
    nav_lines = (sim_env["output"] / ACTIVE_A / "nav_daily.csv").read_text(
        encoding="utf-8"
    ).splitlines()
    assert len(nav_lines) == 1 + 5  # header + 5 accounts
    assert (sim_env["output"] / "summary_latest.md").is_file()
    assert (sim_env["output"] / "summary_daily.csv").is_file()


def test_cli_same_day_rerun_is_skipped_byte_identical(sim_env):
    run(sim_env, as_of=DAYS[2])
    before = snapshot(sim_env["output"])
    outcome = run(sim_env, as_of=DAYS[2])
    statuses = {r["ticker"]: r["status"] for r in outcome["results"]}
    assert statuses == {ACTIVE_A: "SKIPPED", ACTIVE_B: "SKIPPED"}
    assert snapshot(sim_env["output"]) == before, "同日重跑不得改变任何账本字节"


def test_cli_resume_advances_next_day(sim_env):
    run(sim_env, as_of=DAYS[2])
    outcome = run(sim_env, as_of=DAYS[3])
    statuses = {r["ticker"]: r["status"] for r in outcome["results"]}
    assert statuses[ACTIVE_A] == "OK"
    nav = (sim_env["output"] / ACTIVE_A / "nav_daily.csv").read_text(
        encoding="utf-8"
    ).splitlines()
    assert len(nav) == 1 + 10  # 两个交易日 × 5 账户
    state = json.loads((sim_env["output"] / ACTIVE_A / "state.json").read_text(encoding="utf-8"))
    assert state["last_processed_date"] == DAYS[3]


def test_cli_1530_gate_blocks_today_before_1530(sim_env, monkeypatch):
    import src.run_daily_sim as runner

    # 日历覆盖到 2026-12-31，"今天" = 2026-12-03。
    monkeypatch.setattr(
        runner, "_beijing_now", lambda: datetime(2026, 12, 3, 14, 0, tzinfo=CST),
    )
    outcome = run_daily_sim(config_path=write_sim_config(sim_env))
    assert outcome["target"] == DAYS[2], "15:30 前不得推进当日"
    monkeypatch.setattr(
        runner, "_beijing_now", lambda: datetime(2026, 12, 3, 15, 31, tzinfo=CST),
    )
    outcome = run_daily_sim(config_path=write_sim_config(sim_env))
    assert outcome["target"] == DAYS[3]


def test_as_of_today_respects_1530_gate_and_history_dates_unaffected(sim_env):
    # "今天" = 2026-12-03：--as-of 指到今天，15:30 前同样不推进到今天。
    early = datetime(2026, 12, 3, 14, 0, tzinfo=CST)
    outcome = run_daily_sim(
        config_path=write_sim_config(sim_env), as_of=DAYS[3], now=early,
    )
    assert outcome["target"] == DAYS[2], "--as-of 与正常模式同受 15:30 门禁约束"
    late = datetime(2026, 12, 3, 15, 31, tzinfo=CST)
    outcome = run_daily_sim(
        config_path=write_sim_config(sim_env), as_of=DAYS[3], now=late,
    )
    assert outcome["target"] == DAYS[3]
    # 历史日期不受影响。
    outcome = run_daily_sim(
        config_path=write_sim_config(sim_env), as_of=DAYS[1], now=early,
    )
    assert outcome["target"] == DAYS[1]


def test_lagged_resume_reports_incomplete_not_skipped(sim_env):
    """检查点已达行情截止但未达目标日时归为未完成，不再误报 SKIPPED。"""
    run(sim_env, as_of=DAYS[2])
    outcome = run(sim_env, as_of=DAYS[3])
    statuses = {r["ticker"]: r["status"] for r in outcome["results"]}
    assert statuses[ACTIVE_A] == "OK"
    result_b = next(r for r in outcome["results"] if r["ticker"] == ACTIVE_B)
    assert result_b["status"] == "OK", "数据滞后不再误报 SKIPPED"
    assert result_b["complete"] is False
    assert "停止" in result_b["lag_note"]
    assert outcome["incomplete"] == [ACTIVE_B], "滞后标的计入未完成，与 summary 口径一致"
    summary = (sim_env["output"] / "summary_latest.md").read_text(encoding="utf-8")
    assert "总账不完整" in summary and ACTIVE_B in summary
    # 同日重跑：已完成的仍为 SKIPPED，滞后的仍如实汇报。
    outcome = run(sim_env, as_of=DAYS[3])
    statuses = {r["ticker"]: r["status"] for r in outcome["results"]}
    assert statuses == {ACTIVE_A: "SKIPPED", ACTIVE_B: "OK"}


def test_cli_exit_archives_round_and_restore_starts_new_round(sim_env):
    run(sim_env, as_of=DAYS[2])
    write_watchlist(sim_env, {ACTIVE_A: "active", ACTIVE_B: "watch"})
    outcome = run(sim_env, as_of=DAYS[3])
    statuses = {r["ticker"]: r["status"] for r in outcome["results"]}
    assert ACTIVE_B not in statuses
    archives = archived_rounds(sim_env, ACTIVE_B)
    assert len(archives) == 1 and archives[0].name == f"{DAYS[2]}_{DAYS[2]}"
    archived_state = json.loads((archives[0] / "state.json").read_text(encoding="utf-8"))
    assert archived_state["last_processed_date"] == DAYS[2], "退出轮按最后记账资产冻结"
    assert not (sim_env["output"] / ACTIVE_B).exists(), "退出后当前目录只放当前轮"
    symbol_config = json.loads(
        (sim_env["configs"] / f"{ACTIVE_B}.json").read_text(encoding="utf-8")
    )
    assert symbol_config["start_date"] is None, "退出后起算日清空，恢复时另起一轮"

    # 同日恢复（目标日已在归档轮完成）：不重开、不重跑，SKIPPED 且无新账本。
    write_watchlist(sim_env, {ACTIVE_A: "active", ACTIVE_B: "active"})
    outcome = run(sim_env, as_of=DAYS[2])
    statuses = {r["ticker"]: r["status"] for r in outcome["results"]}
    assert statuses[ACTIVE_B] == "SKIPPED", "恢复自下一未记账交易日起生效，同日不重开"
    assert not (sim_env["output"] / ACTIVE_B).exists(), "同日恢复不建新账本"
    assert outcome["incomplete"] == [], "归档轮已完成目标日，不误报未完成"

    # 下一未记账交易日（12-03）数据仍缺失：推迟生效，历史已记账至 12-02。
    outcome = run(sim_env, as_of=DAYS[3])
    result_b = next(r for r in outcome["results"] if r["ticker"] == ACTIVE_B)
    assert result_b["status"] == "OK" and result_b["complete"] is False
    assert "恢复生效日" in result_b["lag_note"]
    assert not (sim_env["output"] / ACTIVE_B).exists(), "生效日数据未齐备不另起一轮"
    assert json.loads(
        (sim_env["configs"] / f"{ACTIVE_B}.json").read_text(encoding="utf-8")
    )["start_date"] is None

    # 补齐 12-03/12-04 行情后恢复生效：新轮自下一未记账交易日 12-03 另起。
    (sim_env["tdx"] / ACTIVE_B / "20261205_150000.csv").write_text(
        bar_rows(FULL_DATES), encoding="utf-8"
    )
    outcome = run(sim_env, as_of=DAYS[3])
    statuses = {r["ticker"]: r["status"] for r in outcome["results"]}
    assert statuses[ACTIVE_B] == "OK" and statuses[ACTIVE_B] != "SKIPPED"
    new_state = json.loads(
        (sim_env["output"] / ACTIVE_B / "state.json").read_text(encoding="utf-8")
    )
    assert new_state["start_date"] == DAYS[3], "恢复另起一轮（自下一未记账交易日）"
    assert new_state["last_processed_date"] == DAYS[3]
    assert len(archived_rounds(sim_env, ACTIVE_B)) == 1, "旧轮保持可读"
    archived_trades = (archives[0] / "trades.csv").read_text(encoding="utf-8")
    assert "SELL" not in archived_trades, "退出与恢复都不造卖单"


def test_cli_capital_change_archives_old_round_and_starts_new(sim_env):
    run(sim_env, as_of=DAYS[2])
    config_path = sim_env["configs"] / f"{ACTIVE_A}.json"
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    payload["initial_capital"] = 50000.0
    config_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    run(sim_env, as_of=DAYS[3])
    archives = list((sim_env["archive"] / "rounds" / ACTIVE_A).iterdir())
    assert len(archives) == 1 and archives[0].name == f"{DAYS[2]}_{DAYS[2]}"
    archived_state = json.loads((archives[0] / "state.json").read_text(encoding="utf-8"))
    assert archived_state["initial_capital"] == 100000.0
    new_state = json.loads(
        (sim_env["output"] / ACTIVE_A / "state.json").read_text(encoding="utf-8")
    )
    assert new_state["initial_capital"] == 50000.0
    assert new_state["start_date"] == DAYS[3]


def test_cli_same_day_capital_change_defers_and_keeps_history(sim_env):
    """已完成交易日改本金后同日重跑：不归档不重跑不覆盖，下一有效日再另起。"""
    run(sim_env, as_of=DAYS[2])
    daily_before = (sim_env["output"] / "summary_daily.csv").read_text(encoding="utf-8")
    config_path = sim_env["configs"] / f"{ACTIVE_A}.json"
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    payload["initial_capital"] = 130000.0
    config_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    outcome = run(sim_env, as_of=DAYS[2])
    statuses = {r["ticker"]: r["status"] for r in outcome["results"]}
    assert statuses[ACTIVE_A] == "SKIPPED", "同日改本金推迟生效，不归档不重跑"
    assert archived_rounds(sim_env, ACTIVE_A) == [], "同日不归档旧轮"
    assert outcome["incomplete"] == [], "目标日已在旧轮完成，不算未完成"
    daily_after = (sim_env["output"] / "summary_daily.csv").read_text(encoding="utf-8")
    assert daily_after == daily_before, "同日改本金重跑不得改变总账任何一行"

    # 下一有效日（12-03）数据齐备：归档旧轮，自 12-03 以新本金另起，不算盈亏。
    run(sim_env, as_of=DAYS[3])
    archives = archived_rounds(sim_env, ACTIVE_A)
    assert len(archives) == 1 and archives[0].name == f"{DAYS[2]}_{DAYS[2]}"
    new_state = json.loads(
        (sim_env["output"] / ACTIVE_A / "state.json").read_text(encoding="utf-8")
    )
    assert new_state["initial_capital"] == 130000.0
    assert new_state["start_date"] == DAYS[3], "改本金自下一未记账交易日起算"
    daily = (sim_env["output"] / "summary_daily.csv").read_text(encoding="utf-8")
    for row in daily_before.splitlines():
        assert row in daily.splitlines(), "组合历史行保持原值"


# ---------------------------------------------------------------- 6t06r1 返工回归

NEW_ACTIVE = "510300.SH"


def add_symbol_data(env: dict[str, Path], ticker: str) -> None:
    """为新标的准备齐备的行情与权益台账条目（不改变 watchlist 状态）。"""
    (env["tdx"] / ticker).mkdir(parents=True, exist_ok=True)
    (env["tdx"] / ticker / "20261204_150000.csv").write_text(
        bar_rows(FULL_DATES), encoding="utf-8"
    )
    ledger_path = env["root"] / "upstream" / "ledger.json"
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    ledger["cash_dividends_by_symbol"][ticker] = []
    ledger["splits_by_symbol"][ticker] = []
    write_json(ledger_path, ledger)


def write_ledger(env: dict[str, Path], as_of: str, coverage: dict[str, str] | None) -> None:
    symbols = list(dict.fromkeys([BENCHMARK, ACTIVE_A, ACTIVE_B, *(coverage or {})]))
    payload = {
        "schema_version": "2.0.0",
        "as_of": as_of,
        "cash_dividends_by_symbol": {sym: [] for sym in symbols},
        "splits_by_symbol": {sym: [] for sym in symbols},
    }
    if coverage is not None:
        payload["coverage_by_symbol"] = coverage
    write_json(env["root"] / "upstream" / "ledger.json", payload)


def write_watchlist_with_new(env: dict[str, Path], statuses: dict[str, str]) -> None:
    write_json(
        env["watchlist"],
        {
            "benchmark": BENCHMARK,
            "universe": [
                {"symbol": BENCHMARK, "name": "沪深300ETF", "role": "benchmark", "status": "watch"},
                {"symbol": ACTIVE_A, "name": "证券ETF", "role": "sector",
                 "status": statuses.get(ACTIVE_A, "active")},
                {"symbol": ACTIVE_B, "name": "光伏ETF", "role": "sector",
                 "status": statuses.get(ACTIVE_B, "active"), "trade_ticker": "159205.SZ"},
                {"symbol": NEW_ACTIVE, "name": "沪深300增强ETF", "role": "sector",
                 "status": statuses.get(NEW_ACTIVE, "watch")},
            ],
        },
    )


def test_cli_same_day_exit_defers_archive_and_keeps_summary(sim_env):
    """缺陷1：已完成交易日退出同日重跑不归档、不清 start_date、summary 同日不变。"""
    run(sim_env, as_of=DAYS[2])
    daily_before = (sim_env["output"] / "summary_daily.csv").read_text(encoding="utf-8")
    summary_before = (sim_env["output"] / "summary_latest.md").read_text(encoding="utf-8")
    write_watchlist(sim_env, {ACTIVE_A: "active", ACTIVE_B: "watch"})

    outcome = run(sim_env, as_of=DAYS[2])
    statuses = {r["ticker"]: r["status"] for r in outcome["results"]}
    assert statuses == {ACTIVE_A: "SKIPPED"}
    assert archived_rounds(sim_env, ACTIVE_B) == [], "同日退出不归档旧轮"
    assert (sim_env["output"] / ACTIVE_B / "state.json").is_file(), "未归档退出标的留在 output"
    symbol_config = json.loads(
        (sim_env["configs"] / f"{ACTIVE_B}.json").read_text(encoding="utf-8")
    )
    assert symbol_config["start_date"] == DAYS[2], "同日退出不清空 start_date"
    assert (sim_env["output"] / "summary_daily.csv").read_text(
        encoding="utf-8"
    ) == daily_before, "同日退出重跑不得改变总账任何一行"
    after_lines = (sim_env["output"] / "summary_latest.md").read_text(
        encoding="utf-8"
    ).splitlines()
    before_lines = summary_before.splitlines()
    assert len(after_lines) == len(before_lines)
    for b, a in zip(before_lines, after_lines):
        if b != a:
            assert any(tag in b for tag in ("生成时间", "在跟 active 标的")), (
                f"同日退出不得改变汇总实质内容: {b!r} -> {a!r}"
            )

    # 下一未记账交易日（12-03）：退出正常生效，归档冻结且无卖单。
    outcome = run(sim_env, as_of=DAYS[3])
    statuses = {r["ticker"]: r["status"] for r in outcome["results"]}
    assert statuses == {ACTIVE_A: "OK"}
    archives = archived_rounds(sim_env, ACTIVE_B)
    assert len(archives) == 1 and archives[0].name == f"{DAYS[2]}_{DAYS[2]}"
    archived_state = json.loads((archives[0] / "state.json").read_text(encoding="utf-8"))
    assert archived_state["last_processed_date"] == DAYS[2], "退出轮按最后记账资产冻结"
    assert "SELL" not in (archives[0] / "trades.csv").read_text(encoding="utf-8"), "退出不造卖单"
    symbol_config = json.loads(
        (sim_env["configs"] / f"{ACTIVE_B}.json").read_text(encoding="utf-8")
    )
    assert symbol_config["start_date"] is None, "下一有效日归档后清空 start_date"
    daily = (sim_env["output"] / "summary_daily.csv").read_text(encoding="utf-8")
    for row in daily_before.splitlines():
        assert row in daily.splitlines(), "退出归档后已记账历史行保持原值"
    rows_1203 = [l for l in daily.splitlines() if l.startswith(f"{DAYS[3]},")]
    assert any(",1," in l for l in rows_1203), "12-03 组合行只含仍在跟标的"


def test_cli_same_day_new_active_defers_on_completed_day(sim_env):
    """缺陷2：已完成交易日新增 active 标的同日 SKIPPED 推迟，不覆写已完成组合历史。"""
    add_symbol_data(sim_env, NEW_ACTIVE)
    run(sim_env, as_of=DAYS[2])
    daily_before = (sim_env["output"] / "summary_daily.csv").read_text(encoding="utf-8")
    write_watchlist_with_new(sim_env, {NEW_ACTIVE: "active"})

    outcome = run(sim_env, as_of=DAYS[2])
    result = next(r for r in outcome["results"] if r["ticker"] == NEW_ACTIVE)
    assert result["status"] == "SKIPPED" and result["deferred_new"] is True
    assert "推迟" in result["reason"]
    assert not (sim_env["output"] / NEW_ACTIVE).exists(), "已完成日同日新增不建账"
    assert not (sim_env["configs"] / f"{NEW_ACTIVE}.json").exists(), "推迟新增不落盘自动配置"
    assert (sim_env["output"] / "summary_daily.csv").read_text(
        encoding="utf-8"
    ) == daily_before, "已完成组合历史不被覆写"
    assert outcome["incomplete"] == [], "推迟新增不算未完成"
    summary = (sim_env["output"] / "summary_latest.md").read_text(encoding="utf-8")
    assert "推迟至下一未记账交易日起算建账" in summary and NEW_ACTIVE in summary
    assert "总账不完整" not in summary

    # 下一未记账交易日（12-03）：新轮独立起算，分母正确计入三只标的。
    # （先补齐 ACTIVE_B 12-03 行情，使当日可完整记账以验证分母。）
    (sim_env["tdx"] / ACTIVE_B / "20261205_150000.csv").write_text(
        bar_rows(FULL_DATES), encoding="utf-8"
    )
    outcome = run(sim_env, as_of=DAYS[3])
    result = next(r for r in outcome["results"] if r["ticker"] == NEW_ACTIVE)
    assert result["status"] == "OK" and result["complete"] is True
    assert outcome["incomplete"] == []
    new_state = json.loads(
        (sim_env["output"] / NEW_ACTIVE / "state.json").read_text(encoding="utf-8")
    )
    assert new_state["start_date"] == DAYS[3], "新增标的自下一未记账交易日独立起算"
    nav_new = (sim_env["output"] / NEW_ACTIVE / "nav_daily.csv").read_text(encoding="utf-8")
    assert DAYS[3] in nav_new and DAYS[2] not in nav_new, "新轮不含历史日"
    daily = (sim_env["output"] / "summary_daily.csv").read_text(encoding="utf-8")
    for row in daily_before.splitlines():
        assert row in daily.splitlines(), "新增生效不倒改已完成历史"
    rows_1203 = [l for l in daily.splitlines() if l.startswith(f"{DAYS[3]},")]
    c_row = next(l for l in rows_1203 if ",C," in l)
    assert ",3," in c_row, "12-03 组合行计入三只在跟标的"


def test_cli_new_active_can_start_on_incomplete_day(sim_env):
    """缺陷2：未完整记账日（临时总账）新增标的可正常起算，补齐后完善当日总账。"""
    add_symbol_data(sim_env, NEW_ACTIVE)
    run(sim_env, as_of=DAYS[2])
    # ACTIVE_B 行情只到 12-02：12-03 为未完整记账的临时总账。
    outcome = run(sim_env, as_of=DAYS[3])
    assert outcome["incomplete"] == [ACTIVE_B]
    write_watchlist_with_new(sim_env, {NEW_ACTIVE: "active"})

    outcome = run(sim_env, as_of=DAYS[3])
    result = next(r for r in outcome["results"] if r["ticker"] == NEW_ACTIVE)
    assert result["status"] == "OK", "未完整记账日新增标的可正常起算建账，不永久锁日"
    nav_new = (sim_env["output"] / NEW_ACTIVE / "nav_daily.csv").read_text(encoding="utf-8")
    assert DAYS[3] in nav_new

    # 补齐 ACTIVE_B 数据后同日重跑：新标的同日 SKIPPED，B 完成记账完善当日总账。
    (sim_env["tdx"] / ACTIVE_B / "20261205_150000.csv").write_text(
        bar_rows(FULL_DATES), encoding="utf-8"
    )
    outcome = run(sim_env, as_of=DAYS[3])
    statuses = {r["ticker"]: r["status"] for r in outcome["results"]}
    assert statuses == {ACTIVE_A: "SKIPPED", ACTIVE_B: "OK", NEW_ACTIVE: "SKIPPED"}
    assert outcome["incomplete"] == []
    daily = (sim_env["output"] / "summary_daily.csv").read_text(encoding="utf-8")
    rows_1203 = [l for l in daily.splitlines() if l.startswith(f"{DAYS[3]},")]
    c_row = next(l for l in rows_1203 if ",C," in l)
    assert ",3," in c_row, "补齐后当日总账完善为三只在跟标的"


def test_cli_same_day_new_active_defers_on_repeated_reruns(sim_env):
    """回归：已完成日新增 active 标的连续两次同日重跑均 SKIPPED，不落盘配置、不覆写历史。"""
    add_symbol_data(sim_env, NEW_ACTIVE)
    run(sim_env, as_of=DAYS[2])
    daily_before = (sim_env["output"] / "summary_daily.csv").read_text(encoding="utf-8")
    write_watchlist_with_new(sim_env, {NEW_ACTIVE: "active"})

    for attempt in (1, 2):
        outcome = run(sim_env, as_of=DAYS[2])
        result = next(r for r in outcome["results"] if r["ticker"] == NEW_ACTIVE)
        assert result["status"] == "SKIPPED" and result["deferred_new"] is True, (
            f"第 {attempt} 次同日重跑必须仍为 SKIPPED 推迟"
        )
        assert outcome["incomplete"] == []
        assert not (sim_env["output"] / NEW_ACTIVE).exists(), f"第 {attempt} 次重跑不得建账"
        assert not (sim_env["configs"] / f"{NEW_ACTIVE}.json").exists(), (
            f"第 {attempt} 次推迟新增不得落盘自动配置"
        )
        assert (sim_env["output"] / "summary_daily.csv").read_text(
            encoding="utf-8"
        ) == daily_before, f"第 {attempt} 次重跑 summary_daily.csv 必须逐字节不变"


def test_cli_same_day_new_active_with_precreated_config_still_defers(sim_env):
    """回归：预建 configs/<new>.json (start_date: null) 后同日加入 active 仍推迟，不覆写历史。"""
    add_symbol_data(sim_env, NEW_ACTIVE)
    run(sim_env, as_of=DAYS[2])
    daily_before = (sim_env["output"] / "summary_daily.csv").read_text(encoding="utf-8")

    # 预建配置文件（start_date: null、自定义本金），再把该标的加入 active。
    precreated_path = sim_env["configs"] / f"{NEW_ACTIVE}.json"
    write_json(
        precreated_path,
        {
            "ticker": NEW_ACTIVE,
            "start_date": None,
            "initial_capital": 150000.0,
            "commission_rate": 0.0001,
            "min_commission": 5.0,
            "stamp_duty_rate": 0.0,
            "lot_size": 100,
            "dividend_reinvest": True,
        },
    )
    write_watchlist_with_new(sim_env, {NEW_ACTIVE: "active"})

    for attempt in (1, 2):
        outcome = run(sim_env, as_of=DAYS[2])
        result = next(r for r in outcome["results"] if r["ticker"] == NEW_ACTIVE)
        assert result["status"] == "SKIPPED" and result["deferred_new"] is True, (
            f"预建配置第 {attempt} 次同日运行必须仍为 SKIPPED 推迟"
        )
        assert outcome["incomplete"] == []
        assert not (sim_env["output"] / NEW_ACTIVE).exists(), "预建配置推迟不得建当日账本"
        assert json.loads(precreated_path.read_text(encoding="utf-8"))["start_date"] is None
        assert (sim_env["output"] / "summary_daily.csv").read_text(
            encoding="utf-8"
        ) == daily_before, "预建配置同日新增不得覆写已完成历史"

    # 下一有效日（12-03）以预建本金正常起算。
    (sim_env["tdx"] / ACTIVE_B / "20261205_150000.csv").write_text(
        bar_rows(FULL_DATES), encoding="utf-8"
    )
    outcome = run(sim_env, as_of=DAYS[3])
    result = next(r for r in outcome["results"] if r["ticker"] == NEW_ACTIVE)
    assert result["status"] == "OK" and result["complete"] is True
    new_state = json.loads(
        (sim_env["output"] / NEW_ACTIVE / "state.json").read_text(encoding="utf-8")
    )
    assert new_state["start_date"] == DAYS[3] and new_state["initial_capital"] == 150000.0


def test_cli_blocked_incomplete_day_allows_completion_and_new_active(sim_env):
    """回归：BLOCKED 形成的未完整临时总账日，补齐后原标的与同日新增均可正常起算完善。"""
    add_symbol_data(sim_env, NEW_ACTIVE)
    # 首次在 DAYS[2] 运行，ACTIVE_B 权益覆盖滞后到 DAYS[1] → BLOCKED，形成未完整临时总账。
    write_ledger(sim_env, CAL_END, {
        BENCHMARK: DAYS[2],
        ACTIVE_A: DAYS[2],
        ACTIVE_B: DAYS[1],
        NEW_ACTIVE: DAYS[2],
    })
    outcome = run(sim_env, as_of=DAYS[2])
    statuses = {r["ticker"]: r["status"] for r in outcome["results"]}
    assert statuses == {ACTIVE_A: "OK", ACTIVE_B: "BLOCKED"}
    assert outcome["incomplete"] == [ACTIVE_B]
    assert not (sim_env["output"] / ACTIVE_B / "state.json").exists()
    assert "总账不完整" in (sim_env["output"] / "summary_latest.md").read_text(encoding="utf-8")

    # 补齐权益覆盖并同日新增 NEW_ACTIVE：未完成日不得锁死，ACTIVE_B 与 NEW_ACTIVE 均正常起算。
    write_ledger(sim_env, CAL_END, {
        BENCHMARK: DAYS[2],
        ACTIVE_A: DAYS[2],
        ACTIVE_B: DAYS[2],
        NEW_ACTIVE: DAYS[2],
    })
    write_watchlist_with_new(sim_env, {NEW_ACTIVE: "active"})
    outcome = run(sim_env, as_of=DAYS[2])
    statuses = {r["ticker"]: r["status"] for r in outcome["results"]}
    assert statuses == {ACTIVE_A: "SKIPPED", ACTIVE_B: "OK", NEW_ACTIVE: "OK"}
    assert outcome["incomplete"] == []
    daily = (sim_env["output"] / "summary_daily.csv").read_text(encoding="utf-8")
    rows_1202 = [l for l in daily.splitlines() if l.startswith(f"{DAYS[2]},")]
    c_row = next(l for l in rows_1202 if ",C," in l)
    assert ",3," in c_row, "未完成临时总账日补齐后应完善为三只在跟标的"


def test_cli_capital_change_blocked_gate_keeps_old_round(sim_env):
    """缺陷3：改本金遇权益门禁 BLOCKED 时归档与 start_date 重置均不发生。"""
    run(sim_env, as_of=DAYS[2])
    config_path = sim_env["configs"] / f"{ACTIVE_A}.json"
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    payload["initial_capital"] = 130000.0
    config_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    # 12-03 日线齐备但权益覆盖仅到 12-02 → 门禁 BLOCKED。
    write_ledger(sim_env, CAL_END, {
        sym: "2026-12-02" for sym in (BENCHMARK, ACTIVE_A, ACTIVE_B)
    })

    outcome = run(sim_env, as_of=DAYS[3])
    result = next(r for r in outcome["results"] if r["ticker"] == ACTIVE_A)
    assert result["status"] == "BLOCKED"
    assert archived_rounds(sim_env, ACTIVE_A) == [], "门禁未过不得提前归档旧轮"
    state = json.loads((sim_env["output"] / ACTIVE_A / "state.json").read_text(encoding="utf-8"))
    assert state["initial_capital"] == 100000.0 and state["last_processed_date"] == DAYS[2]
    assert state["start_date"] == DAYS[2], "start_date 不得被清空"
    assert json.loads(config_path.read_text(encoding="utf-8"))["start_date"] == DAYS[2]

    # 权益覆盖补齐后重跑：归档与新轮正常发生。
    write_ledger(sim_env, CAL_END, {
        sym: "2026-12-03" for sym in (BENCHMARK, ACTIVE_A, ACTIVE_B)
    })
    outcome = run(sim_env, as_of=DAYS[3])
    result = next(r for r in outcome["results"] if r["ticker"] == ACTIVE_A)
    assert result["status"] == "OK" and result["complete"] is True
    archives = archived_rounds(sim_env, ACTIVE_A)
    assert len(archives) == 1 and archives[0].name == f"{DAYS[2]}_{DAYS[2]}"
    archived_state = json.loads((archives[0] / "state.json").read_text(encoding="utf-8"))
    assert archived_state["initial_capital"] == 100000.0
    new_state = json.loads(
        (sim_env["output"] / ACTIVE_A / "state.json").read_text(encoding="utf-8")
    )
    assert new_state["initial_capital"] == 130000.0 and new_state["start_date"] == DAYS[3]


def test_cli_missing_data_stops_symbol_without_fake_rows(sim_env):
    """新轮缺目标日数据：不起算不建账，start_date 保持 null，CLI 非零。"""
    outcome = run(sim_env, as_of=DAYS[4])
    result_b = next(r for r in outcome["results"] if r["ticker"] == ACTIVE_B)
    assert result_b["status"] == "NO_DATA"
    assert "保持 null" in result_b["reason"]
    assert not (sim_env["output"] / ACTIVE_B / "state.json").exists(), "缺目标日数据不建账"
    assert not (sim_env["output"] / ACTIVE_B / "nav_daily.csv").exists()
    symbol_config = json.loads(
        (sim_env["configs"] / f"{ACTIVE_B}.json").read_text(encoding="utf-8")
    )
    assert symbol_config["start_date"] is None, "起算日不提前"
    assert outcome["incomplete"] == [ACTIVE_B]
    summary = (sim_env["output"] / "summary_latest.md").read_text(encoding="utf-8")
    assert "总账不完整" in summary and ACTIVE_B in summary
    # 已齐备标的正常记账，不受滞后标的阻断。
    state_a = json.loads(
        (sim_env["output"] / ACTIVE_A / "state.json").read_text(encoding="utf-8")
    )
    assert state_a["last_processed_date"] == DAYS[4]

    # 补齐后重试：以当时目标日（12-04）起算建账，不重复交易。
    (sim_env["tdx"] / ACTIVE_B / "20261205_150000.csv").write_text(
        bar_rows(FULL_DATES), encoding="utf-8"
    )
    outcome = run(sim_env, as_of=DAYS[4])
    statuses = {r["ticker"]: r["status"] for r in outcome["results"]}
    assert statuses == {ACTIVE_A: "SKIPPED", ACTIVE_B: "OK"}
    assert outcome["incomplete"] == []
    nav_b = (sim_env["output"] / ACTIVE_B / "nav_daily.csv").read_text(encoding="utf-8")
    assert DAYS[4] in nav_b and DAYS[3] not in nav_b, "新轮自目标日 12-04 起算一次建账"


def test_cli_exit_code_nonzero_when_incomplete(sim_env, monkeypatch):
    """任何 active 标的未完成目标日，CLI 返回非零；全部完成返回 0。"""
    import src.run_daily_sim as runner

    monkeypatch.setattr(
        runner, "_beijing_now", lambda: datetime(2026, 12, 4, 18, 0, tzinfo=CST),
    )
    config_path = str(write_sim_config(sim_env))
    assert runner.main(["--config", config_path, "--as-of", DAYS[4]]) == 2, (
        "515790 缺 12-03/12-04 行情，目标日未完成必须非零"
    )
    (sim_env["tdx"] / ACTIVE_B / "20261205_150000.csv").write_text(
        bar_rows(FULL_DATES), encoding="utf-8"
    )
    assert runner.main(["--config", config_path, "--as-of", DAYS[4]]) == 0
    assert runner.main(["--config", config_path, "--as-of", DAYS[4]]) == 0, "同日重复返回 0"


def test_cli_from_scratch_replays_round_from_start(sim_env):
    run(sim_env, as_of=DAYS[2])
    run(sim_env, as_of=DAYS[3])
    incremental_nav = (sim_env["output"] / ACTIVE_A / "nav_daily.csv").read_text(encoding="utf-8")
    run(sim_env, as_of=DAYS[3], from_scratch=True)
    replay_nav = (sim_env["output"] / ACTIVE_A / "nav_daily.csv").read_text(encoding="utf-8")
    assert incremental_nav.splitlines() == replay_nav.splitlines(), "增量与重放逐字节一致"


def test_cli_dry_run_writes_nothing(sim_env):
    run(sim_env, as_of=DAYS[2])
    before = snapshot(sim_env["output"])
    before_configs = snapshot(sim_env["configs"])
    outcome = run(sim_env, as_of=DAYS[3], dry_run=True)
    assert outcome["dry_run"] is True
    assert snapshot(sim_env["output"]) == before
    assert snapshot(sim_env["configs"]) == before_configs


def test_reporter_atomic_write_and_csv_merge(tmp_path):
    from src.reporter import export_nav_daily_csv

    target = tmp_path / "nav_daily.csv"
    export_nav_daily_csv([{"date": "2026-12-01", "account": "A", "nav": 1.0}], target)
    export_nav_daily_csv(
        [{"date": "2026-12-02", "account": "A", "nav": 1.1},
         {"date": "2026-12-01", "account": "A", "nav": 1.0}],
        target,
    )
    lines = target.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3 and lines[1].startswith("2026-12-01")

    original = tmp_path / "atomic.txt"
    original.write_text("old", encoding="utf-8")
    _atomic_write_text(original, "new")
    assert original.read_text(encoding="utf-8") == "new"
    assert not any(tmp_path.glob(".*tmp*")), "临时文件应被清理"


def test_render_csv_sorts_by_key():
    rows = [
        {"date": "2026-12-02", "account": "A", "x": 2},
        {"date": "2026-12-01", "account": "B", "x": 1},
    ]
    text = render_csv(("date", "account", "x"), rows, key=lambda r: (r["date"], r["account"]))
    assert text.splitlines()[1].startswith("2026-12-01,B")


def test_absolute_script_entry_point_works_from_external_cwd(sim_env, tmp_path):
    import subprocess
    import sys

    script = Path(__file__).resolve().parents[1] / "src" / "run_daily_sim.py"
    result = subprocess.run(
        [sys.executable, str(script), "--config", str(write_sim_config(sim_env)),
         "--as-of", DAYS[2], "--dry-run"],
        cwd=tmp_path, capture_output=True, text=True, timeout=120,
        encoding="utf-8", errors="replace",
    )
    assert result.returncode == 0, result.stderr[-2000:]
    assert DAYS[2] in result.stdout
