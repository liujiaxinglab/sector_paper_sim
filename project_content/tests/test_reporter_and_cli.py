from __future__ import annotations

import csv
import json
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

from src.reporter import _atomic_write_text
from src.run_daily_sim import force_rebuild, main, run_daily_sim

CST = timezone(timedelta(hours=8))
WARMUP_END = "2026-11-27"
DAYS = ["2026-11-30", "2026-12-01", "2026-12-02", "2026-12-03"]
BENCHMARK = "159330.SZ"
ACTIVE_A = "512880.SH"
ACTIVE_B = "515790.SH"
SYMBOLS = (BENCHMARK, ACTIVE_A, ACTIVE_B)


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def bar_rows(dates: list[str], close: float = 1.0) -> str:
    lines = ["date,open,high,low,close,amount,volume"]
    for day in dates:
        lines.append(f"{day},{close:.4f},{close+0.005:.4f},{close-0.005:.4f},{close:.4f},10000,10000")
    return "\n".join(lines) + "\n"


def bar_rows_nonbreakout(dates: list[str], target: str) -> str:
    closes = [1.0] * len(dates)
    target_index = dates.index(target)
    closes[target_index - 30] = 1.02
    closes[target_index - 5] = 0.98
    closes[target_index] = 1.0
    lines = ["date,open,high,low,close,amount,volume"]
    for day, close in zip(dates, closes):
        lines.append(f"{day},{close:.4f},{close+0.005:.4f},{close-0.005:.4f},{close:.4f},10000,10000")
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
        "upstream": tmp_path / "upstream",
    }
    full_dates = [
        *pd.bdate_range(end=WARMUP_END, periods=60).strftime("%Y-%m-%d").tolist(),
        *DAYS,
    ]
    for symbol in SYMBOLS:
        symbol_dir = env["tdx"] / symbol
        symbol_dir.mkdir(parents=True, exist_ok=True)
        (symbol_dir / "20261204_150000.csv").write_text(bar_rows(full_dates), encoding="utf-8")

    env["cal"].mkdir(parents=True, exist_ok=True)
    cal_start = pd.bdate_range(end=WARMUP_END, periods=60)[0]
    calendar_dates = pd.date_range(start=cal_start, end="2026-12-31").strftime("%Y-%m-%d").tolist()
    business_days = set(pd.bdate_range(start=cal_start, end="2026-12-31").strftime("%Y-%m-%d"))
    calendar_lines = ["calendar_date,is_trading_day"]
    calendar_lines.extend(f"{day},{1 if day in business_days else 0}" for day in calendar_dates)
    (env["cal"] / "20261204_120000.csv").write_text("\n".join(calendar_lines) + "\n", encoding="utf-8")

    env["ledger"] = env["upstream"] / "ledger.json"
    write_ledger(env, "2026-12-31", {symbol: "2026-12-31" for symbol in SYMBOLS})
    env["regime"] = env["upstream"] / "regime_history.json"
    write_json(
        env["regime"],
        {
            "schema_version": "3.0.0",
            "records_by_symbol": {
                ACTIVE_A: [{"date": DAYS[0], "state": "TRANSITION", "reason": "test anchor"}],
                ACTIVE_B: [{"date": DAYS[0], "state": "TRAP_OFF", "reason": "test anchor"}],
            },
        },
    )
    env["watchlist"] = env["upstream"] / "watchlist.json"
    write_watchlist(env, {})
    env["config"] = write_sim_config(env)
    return env


def write_ledger(env: dict[str, Path], as_of: str, coverage: dict[str, str] | None) -> None:
    payload = {
        "schema_version": "2.0.0",
        "as_of": as_of,
        "cash_dividends_by_symbol": {symbol: [] for symbol in SYMBOLS},
        "splits_by_symbol": {symbol: [] for symbol in SYMBOLS},
    }
    if coverage is not None:
        payload["coverage_by_symbol"] = coverage
    write_json(env["ledger"], payload)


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
                 "status": statuses.get(ACTIVE_B, "active")},
            ],
        },
    )


def write_sim_config(env: dict[str, Path]) -> Path:
    path = env["root"] / "sim_config.json"
    write_json(
        path,
        {
            "project_name": "sector_paper_sim",
            "benchmark": BENCHMARK,
            "configs_dir": str(env["configs"]),
            "output_dir": str(env["output"]),
            "archive_dir": str(env["archive"]),
            "upstream_paths": {
                "tdx_daily_dir": str(env["tdx"]),
                "trade_calendar_dir": str(env["cal"]),
                "corporate_actions_ledger_file": str(env["ledger"]),
                "regime_history_file": str(env["regime"]),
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
    return path


def run(env: dict[str, Path], as_of: str):
    return run_daily_sim(
        config_path=env["config"],
        as_of=as_of,
        now=datetime(2026, 12, 5, 18, 0, tzinfo=CST),
    )


def file_snapshot(root: Path) -> dict[str, bytes]:
    if not root.exists():
        return {}
    return {
        str(path.relative_to(root)): path.read_bytes()
        for path in sorted(root.rglob("*")) if path.is_file()
    }


def summary_dates(path: Path) -> list[str]:
    with path.open(encoding="utf-8", newline="") as stream:
        return sorted({row["date"] for row in csv.DictReader(stream)})


def test_two_day_forward_and_same_day_skip_is_byte_identical(sim_env):
    first = run(sim_env, DAYS[0])
    second = run(sim_env, DAYS[1])
    assert first["summary"]["target"] == DAYS[0]
    assert second["summary"]["target"] == DAYS[1]
    assert summary_dates(sim_env["output"] / "summary_daily.csv") == DAYS[:2]
    with (sim_env["output"] / "summary_daily.csv").open(encoding="utf-8", newline="") as stream:
        first_day_rows = [row for row in csv.DictReader(stream) if row["date"] == DAYS[0]]
    assert len(first_day_rows) == 5
    assert {float(row["begin_assets"]) for row in first_day_rows} == {200000.0}

    before = file_snapshot(sim_env["output"])
    exit_code = main(["--config", str(sim_env["config"]), "--as-of", DAYS[1]])
    after = file_snapshot(sim_env["output"])
    assert exit_code == 0
    assert before == after
    assert len((sim_env["output"] / ACTIVE_A / "trades.csv").read_text(encoding="utf-8").splitlines()) >= 1
    assert (sim_env["output"] / ACTIVE_A / "states" / f"{DAYS[1]}.json").is_file()


def test_missing_two_days_are_backfilled_in_order(sim_env):
    run(sim_env, DAYS[0])
    outcome = run(sim_env, DAYS[3])
    assert [item["date"] for item in outcome["results"] if item["ticker"] == ACTIVE_A] == DAYS[1:]
    assert summary_dates(sim_env["output"] / "summary_daily.csv") == DAYS
    for ticker in (ACTIVE_A, ACTIVE_B):
        snapshots = sorted(p.stem for p in (sim_env["output"] / ticker / "states").glob("*.json"))
        assert snapshots == DAYS


def test_missing_active_bar_blocks_before_any_file_is_written(sim_env):
    run(sim_env, DAYS[0])
    before_output = file_snapshot(sim_env["output"])
    before_configs = file_snapshot(sim_env["configs"])
    before_archive = file_snapshot(sim_env["archive"])

    path = sim_env["tdx"] / ACTIVE_B / "20261204_150000.csv"
    full = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(line for line in full if not line.startswith(DAYS[1] + ",")) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="跑前全检未通过"):
        run(sim_env, DAYS[1])
    assert file_snapshot(sim_env["output"]) == before_output
    assert file_snapshot(sim_env["configs"]) == before_configs
    assert file_snapshot(sim_env["archive"]) == before_archive


def test_missing_equity_coverage_blocks_before_any_file_is_written(sim_env):
    run(sim_env, DAYS[0])
    before_output = file_snapshot(sim_env["output"])
    before_configs = file_snapshot(sim_env["configs"])
    before_archive = file_snapshot(sim_env["archive"])

    write_ledger(
        sim_env, "2026-12-31",
        {BENCHMARK: "2026-12-31", ACTIVE_A: "2026-12-31", ACTIVE_B: DAYS[0]},
    )
    with pytest.raises(ValueError, match="跑前全检未通过"):
        run(sim_env, DAYS[1])
    assert file_snapshot(sim_env["output"]) == before_output
    assert file_snapshot(sim_env["configs"]) == before_configs
    assert file_snapshot(sim_env["archive"]) == before_archive


def test_exit_capital_change_and_archive_collision_are_safe(sim_env):
    run(sim_env, DAYS[0])
    run(sim_env, DAYS[1])

    old_archive = sim_env["archive"] / "rounds" / f"{ACTIVE_A}_{DAYS[0]}_{DAYS[1]}"
    old_archive.mkdir(parents=True)
    (old_archive / "sentinel.txt").write_text("existing archive", encoding="utf-8")

    write_watchlist(sim_env, {ACTIVE_B: "watch"})
    a_config_path = sim_env["configs"] / f"{ACTIVE_A}.json"
    a_config = json.loads(a_config_path.read_text(encoding="utf-8"))
    a_config["initial_capital"] = 200000.0
    write_json(a_config_path, a_config)

    run(sim_env, DAYS[2])

    assert (old_archive / "sentinel.txt").read_text(encoding="utf-8") == "existing archive"
    collision_archive = sim_env["archive"] / "rounds" / f"{ACTIVE_A}_{DAYS[0]}_{DAYS[1]}_2"
    assert (collision_archive / "state.json").is_file()
    exited_archive = sim_env["archive"] / "rounds" / f"{ACTIVE_B}_{DAYS[0]}_{DAYS[1]}"
    assert (exited_archive / "state.json").is_file()
    new_state = json.loads((sim_env["output"] / ACTIVE_A / "state.json").read_text(encoding="utf-8"))
    assert new_state["start_date"] == DAYS[2]
    assert new_state["initial_capital"] == 200000.0
    assert not (sim_env["output"] / ACTIVE_B).exists()

    with (sim_env["output"] / "summary_daily.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    today_rows = [row for row in rows if row["date"] == DAYS[2]]
    assert len(today_rows) == 5
    assert {int(row["tracked_count"]) for row in today_rows} == {1}


def test_force_rebuild_preview_confirm_and_cross_boundary_guard(sim_env):
    for day in DAYS[:3]:
        run(sim_env, day)
    before = file_snapshot(sim_env["output"])

    with pytest.raises(SystemExit) as missing_reason:
        main([
            "--config", str(sim_env["config"]),
            "--force-rebuild", "--from", DAYS[2],
        ])
    assert missing_reason.value.code == 2

    start_preview = force_rebuild(
        config_path=sim_env["config"], from_date=DAYS[0],
        reason="round-start reset preview", confirm=False,
        now=datetime(2026, 12, 5, 18, 0, tzinfo=CST),
    )
    assert start_preview["confirmed"] is False
    assert file_snapshot(sim_env["output"]) == before

    preview = force_rebuild(
        config_path=sim_env["config"], from_date=DAYS[2],
        reason="test preview only", confirm=False,
        now=datetime(2026, 12, 5, 18, 0, tzinfo=CST),
    )
    assert preview["confirmed"] is False
    assert "组合净值与盈亏差额" in preview["comparison"]
    assert "各标的成交变化" in preview["comparison"]
    assert file_snapshot(sim_env["output"]) == before

    confirmed = force_rebuild(
        config_path=sim_env["config"], from_date=DAYS[2],
        reason="test confirmed rebuild", confirm=True,
        now=datetime(2026, 12, 5, 18, 0, tzinfo=CST),
    )
    assert confirmed["confirmed"] is True
    backup = Path(confirmed["backup_dir"])
    assert backup.is_dir()
    assert (backup / "summary_daily.csv").is_file()
    assert file_snapshot(backup) == before
    assert not (sim_env["output"].parent / "output.rebuild_staging").exists()
    assert not list(sim_env["output"].parent.glob("output.rebuild_old*"))
    assert "from=2026-12-02" in (sim_env["archive"] / "override_log.txt").read_text(encoding="utf-8")
    for ticker in (ACTIVE_A, ACTIVE_B):
        assert (sim_env["output"] / ticker / "states" / f"{DAYS[2]}.json").is_file()

    cross_state = {
        "start_date": DAYS[0],
        "last_processed_date": DAYS[2],
        "initial_capital": 100000.0,
    }
    archived = sim_env["archive"] / "rounds" / "old-round"
    archived.mkdir(parents=True)
    write_json(archived / "state.json", cross_state)
    after_confirm = file_snapshot(sim_env["output"])
    with pytest.raises(ValueError, match="跨归档边界，不支持自动重算"):
        force_rebuild(
            config_path=sim_env["config"], from_date=DAYS[1],
            reason="cross boundary", confirm=False,
            now=datetime(2026, 12, 5, 18, 0, tzinfo=CST),
        )
    assert file_snapshot(sim_env["output"]) == after_confirm




def test_force_rebuild_restores_output_if_windows_staging_rename_fails(sim_env, monkeypatch):
    for day in DAYS[:3]:
        run(sim_env, day)
    before = file_snapshot(sim_env["output"])
    original_rename = Path.rename

    def fail_staging_rename(self, target):
        if self.name == "output.rebuild_staging":
            raise OSError("simulated Windows staging rename failure")
        return original_rename(self, target)

    monkeypatch.setattr(Path, "rename", fail_staging_rename)
    with pytest.raises(OSError, match="simulated Windows staging rename failure"):
        force_rebuild(
            config_path=sim_env["config"], from_date=DAYS[2],
            reason="test Windows rollback", confirm=True,
            now=datetime(2026, 12, 5, 18, 0, tzinfo=CST),
        )

    assert file_snapshot(sim_env["output"]) == before
    assert not (sim_env["output"].parent / "output.rebuild_staging").exists()
    assert not list(sim_env["output"].parent.glob("output.rebuild_old*"))
    backups = list((sim_env["archive"] / "manual_backups").iterdir())
    assert len(backups) == 1
    assert file_snapshot(backups[0]) == before


def test_summary_report_keeps_strategy_fees_split_and_b1_channels_visible(sim_env):
    full_dates = pd.bdate_range(end=WARMUP_END, periods=60).strftime("%Y-%m-%d").tolist() + DAYS
    for ticker in SYMBOLS:
        path = sim_env["tdx"] / ticker / "20261204_150000.csv"
        path.write_text(bar_rows_nonbreakout(full_dates, DAYS[3]), encoding="utf-8")
    run(sim_env, DAYS[3])
    report = (sim_env["output"] / "summary_latest.md").read_text(encoding="utf-8")
    assert "A成交笔数" in report and "B1成交笔数" in report and "B2成交笔数" in report
    assert "A手续费" in report and "B1手续费" in report and "B2手续费" in report
    assert "C成交笔数" not in report and "D成交笔数" not in report
    assert "55日突破 1.0200" in report
    assert "20日退出 0.9800" in report
    assert "距现价 +2.00%" in report
    assert "距现价 -2.00%" in report
    assert "55日突破未确认" in report
    assert "20日退出未确认" in report


def test_reporter_atomic_write_and_csv_merge(tmp_path):
    path = tmp_path / "report.md"
    _atomic_write_text(path, "first\n")
    _atomic_write_text(path, "second\n")
    assert path.read_text(encoding="utf-8") == "second\n"
