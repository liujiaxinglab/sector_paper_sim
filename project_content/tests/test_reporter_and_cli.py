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
    archives = list((sim_env["archive"] / "rounds" / ACTIVE_B).iterdir())
    assert len(archives) == 1 and archives[0].name == f"{DAYS[2]}_{DAYS[2]}"
    archived_state = json.loads((archives[0] / "state.json").read_text(encoding="utf-8"))
    assert archived_state["last_processed_date"] == DAYS[2], "退出轮按最后记账资产冻结"
    assert not (sim_env["output"] / ACTIVE_B).exists(), "退出后当前目录只放当前轮"
    symbol_config = json.loads(
        (sim_env["configs"] / f"{ACTIVE_B}.json").read_text(encoding="utf-8")
    )
    assert symbol_config["start_date"] is None, "退出后起算日清空，恢复时另起一轮"

    write_watchlist(sim_env, {ACTIVE_A: "active", ACTIVE_B: "active"})
    run(sim_env, as_of=DAYS[3])
    new_state = json.loads(
        (sim_env["output"] / ACTIVE_B / "state.json").read_text(encoding="utf-8")
    )
    # 515790 行情截至 12-02：新轮从首个有数据交易日另起，与旧轮独立。
    assert new_state["start_date"] == DAYS[2], "恢复另起一轮（从首个有数据交易日）"
    assert len(list((sim_env["archive"] / "rounds" / ACTIVE_B).iterdir())) == 1, "旧轮保持可读"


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


def test_cli_missing_data_stops_symbol_without_fake_rows(sim_env):
    outcome = run(sim_env, as_of=DAYS[4])
    result_b = next(r for r in outcome["results"] if r["ticker"] == ACTIVE_B)
    assert result_b["status"] == "OK"
    assert result_b["complete"] is False
    assert result_b["last_processed_date"] == DAYS[2]
    assert "停止" in result_b["lag_note"]
    nav = (sim_env["output"] / ACTIVE_B / "nav_daily.csv").read_text(encoding="utf-8")
    assert DAYS[3] not in nav and DAYS[4] not in nav, "缺数据不以旧价格推进"
    assert outcome["incomplete"] == [ACTIVE_B]
    summary = (sim_env["output"] / "summary_latest.md").read_text(encoding="utf-8")
    assert "总账不完整" in summary and ACTIVE_B in summary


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
