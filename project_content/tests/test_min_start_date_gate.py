"""Built-in start-date gate tests (isolated tmp_path only, no real ledger touched)."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from src.data_loader import load_sim_config
from src.run_daily_sim import _resolve_min_start_date, main, run_daily_sim

CST = timezone(timedelta(hours=8))
NOW = datetime(2026, 12, 5, 18, 0, tzinfo=CST)
WARMUP_END = "2026-11-27"
DAYS = ["2026-11-30", "2026-12-01", "2026-12-02", "2026-12-03"]
BENCHMARK = "159330.SZ"
ACTIVE_A = "512880.SH"
ACTIVE_B = "515790.SH"
SYMBOLS = (BENCHMARK, ACTIVE_A, ACTIVE_B)
REGIME_START = DAYS[1]  # earliest valid record date in the fixture regime history
_UNSET = object()


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def _bar_rows(dates: list[str], close: float = 1.0) -> str:
    lines = ["date,open,high,low,close,amount,volume"]
    for day in dates:
        lines.append(
            f"{day},{close:.4f},{close + 0.005:.4f},{close - 0.005:.4f},"
            f"{close:.4f},10000,10000"
        )
    return "\n".join(lines) + "\n"


def _write_sim_config(env: dict[str, Any], min_start_date: Any = _UNSET) -> None:
    payload: dict[str, Any] = {
        "project_name": "sector_paper_sim_lab_gate_test",
        "benchmark": BENCHMARK,
        "configs_dir": "runtime/configs",
        "output_dir": "runtime/output",
        "archive_dir": "runtime/archive",
        "market_data_source": "tdx",
        "upstream_paths": {
            "tdx_daily_dir": "upstream/tdx",
            "trade_calendar_dir": "upstream/cal",
            "corporate_actions_ledger_file": "upstream/ledger.json",
            "regime_history_file": "upstream/regime_history.json",
            "watchlist_file": "upstream/watchlist.json",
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
                "step_mode": "atr20_locked",
                "atr_window": 20,
                "min_step_pct": 0.015,
                "grid_levels_each_side": 4,
                "total_slices": 8,
                "initial_slices": 4,
                "initial_position_ratio": 0.5,
            },
        },
    }
    if min_start_date is not _UNSET:
        payload["min_start_date"] = min_start_date
    _write_json(env["config"], payload)


@pytest.fixture
def lab_env(tmp_path: Path) -> dict[str, Any]:
    env: dict[str, Any] = {
        "root": tmp_path,
        "tdx": tmp_path / "upstream" / "tdx",
        "cal": tmp_path / "upstream" / "cal",
        "configs": tmp_path / "runtime" / "configs",
        "output": tmp_path / "runtime" / "output",
        "archive": tmp_path / "runtime" / "archive",
        "upstream": tmp_path / "upstream",
        "config": tmp_path / "sim_config.json",
    }
    full_dates = [
        *pd.bdate_range(end=WARMUP_END, periods=60).strftime("%Y-%m-%d").tolist(),
        *DAYS,
    ]
    for symbol in SYMBOLS:
        symbol_dir = env["tdx"] / symbol
        symbol_dir.mkdir(parents=True, exist_ok=True)
        (symbol_dir / "20261204_150000.csv").write_text(
            _bar_rows(full_dates), encoding="utf-8"
        )

    env["cal"].mkdir(parents=True, exist_ok=True)
    cal_start = pd.bdate_range(end=WARMUP_END, periods=60)[0]
    calendar_dates = pd.date_range(
        start=cal_start, end="2026-12-31"
    ).strftime("%Y-%m-%d").tolist()
    business_days = set(
        pd.bdate_range(start=cal_start, end="2026-12-31").strftime("%Y-%m-%d")
    )
    calendar_lines = ["calendar_date,is_trading_day"]
    calendar_lines.extend(
        f"{day},{1 if day in business_days else 0}" for day in calendar_dates
    )
    (env["cal"] / "20261204_120000.csv").write_text(
        "\n".join(calendar_lines) + "\n", encoding="utf-8"
    )

    _write_json(
        env["upstream"] / "ledger.json",
        {
            "schema_version": "2.0.0",
            "as_of": "2026-12-31",
            "coverage_by_symbol": {symbol: "2026-12-31" for symbol in SYMBOLS},
            "cash_dividends_by_symbol": {symbol: [] for symbol in SYMBOLS},
            "splits_by_symbol": {symbol: [] for symbol in SYMBOLS},
        },
    )
    _write_json(
        env["upstream"] / "regime_history.json",
        {
            "schema_version": "3.0.0",
            "records_by_symbol": {
                ACTIVE_A: [
                    {"date": REGIME_START, "state": "TRANSITION", "reason": "gate anchor"}
                ],
                ACTIVE_B: [
                    {"date": REGIME_START, "state": "TRAP_OFF", "reason": "gate anchor"}
                ],
            },
        },
    )
    _write_json(
        env["upstream"] / "watchlist.json",
        {
            "benchmark": BENCHMARK,
            "universe": [
                {"symbol": BENCHMARK, "name": "沪深300ETF", "role": "benchmark",
                 "status": "watch"},
                {"symbol": ACTIVE_A, "name": "证券ETF", "role": "sector", "status": "active"},
                {"symbol": ACTIVE_B, "name": "光伏ETF", "role": "sector", "status": "active"},
            ],
        },
    )
    _write_sim_config(env, min_start_date="regime_history")
    return env


def _file_snapshot(root: Path) -> dict[str, bytes]:
    if not root.exists():
        return {}
    return {
        str(path.relative_to(root)): path.read_bytes()
        for path in sorted(root.rglob("*")) if path.is_file()
    }


def _run(env: dict[str, Any], as_of: str, *, dry_run: bool = False) -> dict[str, Any]:
    return run_daily_sim(
        config_path=env["config"], as_of=as_of, dry_run=dry_run, now=NOW,
    )


def _skip_message(target: str, min_start: str) -> str:
    return f"[早于起跑日跳过] 目标 {target} < 最早允许起跑日 {min_start}，绝不提前建账"


# --------------------------------------------------------------------------- #
# "regime_history": 早于起跑日跳过且零落盘（dry_run=False 与 dry_run=True）
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("dry_run", [False, True])
def test_regime_history_gate_skips_before_start_with_zero_writes(lab_env, dry_run, capsys):
    before = _file_snapshot(lab_env["root"])
    outcome = _run(lab_env, DAYS[0], dry_run=dry_run)

    assert outcome == {
        "target": DAYS[0],
        "active": [ACTIVE_A, ACTIVE_B],
        "results": [],
        "summary": None,
        "incomplete": [],
        "skipped": True,
        "dry_run": dry_run,
    }
    assert _skip_message(DAYS[0], REGIME_START) in capsys.readouterr().out
    assert not (lab_env["root"] / "runtime").exists()
    assert not lab_env["configs"].exists()
    assert not lab_env["output"].exists()
    assert not lab_env["archive"].exists()
    assert _file_snapshot(lab_env["root"]) == before


def test_regime_history_gate_cli_returns_zero_without_writes(lab_env, capsys):
    before = _file_snapshot(lab_env["root"])
    rc = main(["--config", str(lab_env["config"]), "--as-of", DAYS[0]])

    assert rc == 0
    assert _skip_message(DAYS[0], REGIME_START) in capsys.readouterr().out
    assert not (lab_env["root"] / "runtime").exists()
    assert _file_snapshot(lab_env["root"]) == before


def test_regime_history_gate_skips_latest_warmup_day_too(lab_env, capsys):
    """WARMUP_END 也早于起跑日：跳过且绝不建账。"""
    before = _file_snapshot(lab_env["root"])
    outcome = _run(lab_env, WARMUP_END)

    assert outcome["target"] == WARMUP_END
    assert outcome["skipped"] is True and outcome["dry_run"] is False
    assert _skip_message(WARMUP_END, REGIME_START) in capsys.readouterr().out
    assert not (lab_env["root"] / "runtime").exists()
    assert _file_snapshot(lab_env["root"]) == before


# --------------------------------------------------------------------------- #
# 显式日期 "YYYY-MM-DD"：早于起跑日跳过，等于起跑日放行
# --------------------------------------------------------------------------- #
def test_explicit_date_gate_skips_before_start_and_admits_equal_start(lab_env, capsys):
    _write_sim_config(lab_env, min_start_date=DAYS[2])
    before = _file_snapshot(lab_env["root"])

    skipped = _run(lab_env, DAYS[1])
    assert skipped == {
        "target": DAYS[1],
        "active": [ACTIVE_A, ACTIVE_B],
        "results": [],
        "summary": None,
        "incomplete": [],
        "skipped": True,
        "dry_run": False,
    }
    assert _skip_message(DAYS[1], DAYS[2]) in capsys.readouterr().out
    assert not (lab_env["root"] / "runtime").exists()
    assert _file_snapshot(lab_env["root"]) == before

    admitted = _run(lab_env, DAYS[2])
    assert admitted["target"] == DAYS[2]
    assert admitted["skipped"] is False
    assert admitted["dry_run"] is False
    assert admitted["incomplete"] == []
    assert admitted["results"], "等于起跑日应放行并正常记账"
    assert admitted["summary"] is not None
    assert admitted["summary"]["target"] == DAYS[2]
    assert (lab_env["output"] / "summary_daily.csv").is_file()
    assert admitted["active"] == [ACTIVE_A, ACTIVE_B]


def test_explicit_date_gate_admits_day_after_start(lab_env):
    _write_sim_config(lab_env, min_start_date=DAYS[1])
    outcome = _run(lab_env, DAYS[2])

    assert outcome["target"] == DAYS[2]
    assert outcome["skipped"] is False
    assert outcome["results"] and outcome["summary"] is not None


# --------------------------------------------------------------------------- #
# 非法日期抛 ValueError
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "bad_value",
    [
        "2026-13-01",
        "2026-02-30",
        "2026-2-3",
        "20261217",
        "2026/12/17",
        "not-a-date",
        "2026-12-17T00:00:00",
        20261217,
        True,
    ],
)
def test_invalid_min_start_date_raises_value_error(bad_value):
    with pytest.raises(ValueError, match="min_start_date"):
        _resolve_min_start_date({"min_start_date": bad_value, "upstream_paths": {}})


def test_invalid_min_start_date_config_writes_nothing(lab_env):
    _write_sim_config(lab_env, min_start_date="2026-13-01")
    before = _file_snapshot(lab_env["root"])

    with pytest.raises(ValueError, match="min_start_date"):
        _run(lab_env, DAYS[2])

    assert not (lab_env["root"] / "runtime").exists()
    assert _file_snapshot(lab_env["root"]) == before


# --------------------------------------------------------------------------- #
# 未配置 min_start_date 时不拦截
# --------------------------------------------------------------------------- #
def test_missing_min_start_date_does_not_gate(lab_env):
    _write_sim_config(lab_env)  # 不写 min_start_date，等同正式盘 sim_config.json
    outcome = _run(lab_env, DAYS[0])  # 目标日早于台账最早记录，也不得拦截

    assert outcome["target"] == DAYS[0]
    assert outcome["skipped"] is False
    assert outcome["dry_run"] is False
    assert outcome["incomplete"] == []
    assert outcome["results"]
    assert outcome["summary"] is not None
    assert outcome["summary"]["target"] == DAYS[0]
    assert (lab_env["output"] / "summary_daily.csv").is_file()


def test_absent_none_and_empty_min_start_date_return_none():
    assert _resolve_min_start_date({}) is None
    assert _resolve_min_start_date({"min_start_date": None}) is None
    assert _resolve_min_start_date({"min_start_date": ""}) is None


# --------------------------------------------------------------------------- #
# "regime_history" 解析细节
# --------------------------------------------------------------------------- #
def test_load_sim_config_passes_min_start_date_and_resolves_relative_regime_path(lab_env):
    config = load_sim_config(lab_env["config"])

    assert config["min_start_date"] == "regime_history"
    regime_path = Path(config["upstream_paths"]["regime_history_file"])
    assert regime_path.is_absolute()
    assert regime_path == (lab_env["root"] / "upstream" / "regime_history.json").resolve()
    assert _resolve_min_start_date(config) == REGIME_START


def test_resolve_regime_history_missing_file_returns_none(tmp_path):
    config = {
        "min_start_date": "regime_history",
        "upstream_paths": {"regime_history_file": str(tmp_path / "missing.json")},
    }
    assert _resolve_min_start_date(config) is None


def test_resolve_regime_history_without_valid_dates_returns_none(tmp_path):
    regime = tmp_path / "regime.json"
    _write_json(
        regime,
        {
            "schema_version": "3.0.0",
            "records_by_symbol": {
                "512880.SH": [
                    {"date": "invalid"},
                    {"date": "2026-02-30"},
                    "junk",
                    {"state": "TRANSITION"},
                ],
                "515790.SH": [],
            },
        },
    )
    config = {
        "min_start_date": "regime_history",
        "upstream_paths": {"regime_history_file": str(regime)},
    }
    assert _resolve_min_start_date(config) is None


def test_resolve_regime_history_picks_earliest_valid_date(tmp_path):
    regime = tmp_path / "regime.json"
    _write_json(
        regime,
        {
            "records_by_symbol": {
                "A": [
                    {"date": "2026-12-03"},
                    {"date": "bad"},
                    {"date": "2026-02-30"},
                    {"state": "TRANSITION"},
                ],
                "B": [{"date": "2026-12-05"}, {"date": "2026-12-01"}],
                "C": "not-a-list",
            },
        },
    )
    config = {
        "min_start_date": "regime_history",
        "upstream_paths": {"regime_history_file": str(regime)},
    }
    assert _resolve_min_start_date(config) == "2026-12-01"
