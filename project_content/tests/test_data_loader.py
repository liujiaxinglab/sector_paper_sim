"""Contract tests for V4 data loading: config dirs, watchlist status, regime 3.0.0, ledgers."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.data_loader import (
    REPO_ROOT,
    assess_corporate_actions_gate,
    build_forward_adjusted_daily,
    load_corporate_actions_ledger,
    load_market_bundle,
    load_regime_history,
    load_sim_config,
    load_symbol_config,
    load_tdx_daily,
    load_trade_calendar,
    load_watchlist,
    regime_streak_days,
    resolve_coverage_as_of,
)


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


# ---------------------------------------------------------------- sim_config


def test_formal_sim_config_defaults_to_repo_runtime_dirs() -> None:
    config = load_sim_config()
    assert config["benchmark"] == "159330.SZ"
    assert config["configs_dir"] == str(REPO_ROOT / "configs")
    assert config["output_dir"] == str(REPO_ROOT / "output")
    assert config["archive_dir"] == str(REPO_ROOT / "archive")
    assert config["account_defaults"]["commission_rate"] == pytest.approx(0.00005)
    assert config["account_defaults"]["lot_size"] == 100
    assert "sector_max_weight" not in config["account_defaults"]


def test_sim_config_supports_runtime_dir_overrides(tmp_path: Path) -> None:
    config_path = tmp_path / "elsewhere" / "sim_config.json"
    write_json(
        config_path,
        {
            "benchmark": "159330.SZ",
            "configs_dir": str(tmp_path / "run_configs"),
            "output_dir": str(tmp_path / "run_output"),
            "archive_dir": str(tmp_path / "run_archive"),
            "upstream_paths": {
                "tdx_daily_dir": str(tmp_path / "tdx"),
                "trade_calendar_dir": str(tmp_path / "cal"),
                "corporate_actions_ledger_file": str(tmp_path / "ledger.json"),
                "regime_history_file": str(tmp_path / "regime.json"),
                "watchlist_file": str(tmp_path / "watchlist.json"),
            },
            "account_defaults": {
                "initial_capital": 100000.0,
                "lot_size": 100,
                "commission_rate": 0.00005,
                "min_commission": 0.1,
                "stamp_duty_rate": 0.0,
                "dividend_reinvest": True,
            },
            "strategies": {},
        },
    )
    config = load_sim_config(config_path)
    assert config["configs_dir"] == str(tmp_path / "run_configs")
    assert config["output_dir"] == str(tmp_path / "run_output")
    assert config["archive_dir"] == str(tmp_path / "run_archive")


def test_symbol_config_falls_back_to_defaults_and_validates(tmp_path: Path) -> None:
    defaults = {
        "initial_capital": 100000.0,
        "commission_rate": 0.00005,
        "min_commission": 0.1,
        "stamp_duty_rate": 0.0,
        "lot_size": 100,
        "dividend_reinvest": True,
    }
    missing = load_symbol_config(tmp_path, "512880.SH", defaults)
    assert missing == {"ticker": "512880.SH", "start_date": None, **defaults}
    write_json(
        tmp_path / "512880.SH.json",
        {"ticker": "512880.SH", "start_date": None, "initial_capital": 80000.0},
    )
    partial = load_symbol_config(tmp_path, "512880.SH", defaults)
    assert partial["initial_capital"] == 80000.0
    assert partial["commission_rate"] == pytest.approx(0.00005)
    write_json(tmp_path / "512880.SH.json", {"ticker": "OTHER", "start_date": None})
    with pytest.raises(ValueError, match="ticker mismatch"):
        load_symbol_config(tmp_path, "512880.SH", defaults)


# ---------------------------------------------------------------- watchlist


def test_watchlist_status_is_the_sole_switch(tmp_path: Path) -> None:
    path = tmp_path / "watchlist.json"
    write_json(
        path,
        {
            "benchmark": "159330.SZ",
            "universe": [
                {"symbol": "159330.SZ", "name": "沪深300ETF", "role": "benchmark", "status": "watch"},
                {"symbol": "512880.SH", "name": "证券ETF", "role": "sector", "status": "active"},
                {"symbol": "515790.SH", "name": "光伏ETF", "role": "sector", "status": "active",
                 "trade_ticker": "159205.SZ"},
                {"symbol": "512400.SH", "name": "有色ETF", "role": "sector", "status": "watch"},
                {"symbol": "512480.SH", "name": "半导体ETF", "role": "sector", "status": "archived"},
            ],
        },
    )
    watchlist = load_watchlist(path)
    assert watchlist["benchmark"] == "159330.SZ"
    assert watchlist["active"] == ["512880.SH", "515790.SH"]
    assert watchlist["symbols"]["515790.SH"]["trade_ticker"] == "159205.SZ"
    write_json(path, {"universe": [{"symbol": "X", "status": "bogus"}]})
    with pytest.raises(ValueError, match="unsupported status"):
        load_watchlist(path)


# ---------------------------------------------------------------- regime history 3.0.0


def _regime_history(tmp_path: Path, records=None) -> Path:
    path = tmp_path / "regime_history.json"
    write_json(
        path,
        {
            "schema_version": "3.0.0",
            "records_by_symbol": records or {
                "510720.SH": [
                    {"date": "2026-11-23", "state": "TRANSITION", "reason": "锚点初始化"},
                    {"date": "2026-11-26", "state": "TREND_UP", "reason": "复核通过"},
                    {"date": "2026-12-01", "state": "TRAP_OFF", "reason": "跌破"},
                ]
            },
        },
    )
    return path


def test_regime_history_300_lookup_defaults_to_transition(tmp_path: Path) -> None:
    history = load_regime_history(_regime_history(tmp_path))
    assert history.regime_for("510720.SH", "2026-11-25") == "TRANSITION"
    assert history.regime_for("510720.SH", "2026-11-26") == "TREND_UP"
    assert history.regime_for("518600.SH", "2026-12-02") == "TRANSITION"  # 无记录默认
    assert history.state_start_date("510720.SH", "2026-11-30") == "2026-11-26"


def test_regime_history_validates_schema_and_ascending_dates(tmp_path: Path) -> None:
    path = _regime_history(tmp_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["schema_version"] = "2.0.0"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="schema_version"):
        load_regime_history(path)
    payload["schema_version"] = "3.0.0"
    payload["records_by_symbol"]["510720.SH"].append(
        {"date": "2026-11-26", "state": "TRAP_OFF", "reason": "重复日期"}
    )
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="ascending"):
        load_regime_history(path)


def test_regime_streak_days_counts_trading_days(tmp_path: Path) -> None:
    history = load_regime_history(_regime_history(tmp_path))
    calendar = ["2026-11-23", "2026-11-24", "2026-11-25", "2026-11-26",
                "2026-11-27", "2026-11-30", "2026-12-01"]
    assert regime_streak_days(history, "510720.SH", "2026-11-27", calendar) == 2
    assert regime_streak_days(history, "510720.SH", "2026-11-25", calendar) == 3


# ---------------------------------------------------------------- corporate actions


def _ledger(tmp_path: Path, events=None) -> Path:
    path = tmp_path / "ledger.json"
    write_json(
        path,
        {
            "schema_version": "2.0.0",
            "as_of": "2026-12-02",
            "cash_dividends_by_symbol": {"159330.SZ": [], "512400.SH": []},
            "splits_by_symbol": {"159330.SZ": [], "512400.SH": events or []},
        },
    )
    return path


def test_corporate_actions_ledger_sorts_events_and_validates_schema(tmp_path: Path) -> None:
    path = _ledger(
        tmp_path,
        [
            {"effective_date": "2026-06-03", "factor": 1.05905, "event_status": "VERIFIED",
             "source_class": "official_announcement", "source_pdf": "a.pdf",
             "source_pdf_sha256": "ab" * 32},
            {"effective_date": "2025-01-02", "factor": 2.0, "event_status": "VERIFIED",
             "source_class": "official_announcement", "source_pdf": "b.pdf",
             "source_pdf_sha256": "cd" * 32},
        ],
    )
    ledger = load_corporate_actions_ledger(path)
    factors = [event["factor"] for event in ledger.splits_by_symbol["512400.SH"]]
    assert factors == [2.0, 1.05905]
    assert not ledger.unverified_events


def test_gate_blocks_ledger_gap_and_effective_provisional_events(tmp_path: Path) -> None:
    gate = assess_corporate_actions_gate("2026-12-01", "2026-12-02", [])
    assert not gate["allowed"]
    path = _ledger(
        tmp_path,
        [{"effective_date": "2026-12-01", "factor": 2.0, "event_status": "PROVISIONAL",
          "source_class": "manual"}],
    )
    ledger = load_corporate_actions_ledger(path)
    gate = assess_corporate_actions_gate("2026-12-02", "2026-12-02", ledger.unverified_events)
    assert not gate["allowed"]
    gate = assess_corporate_actions_gate("2026-12-02", "2026-11-30", ledger.unverified_events)
    assert gate["allowed"]


# ---------------------------------------------------------------- coverage_by_symbol


def test_ledger_coverage_by_symbol_optional_field(tmp_path: Path) -> None:
    # 旧台账无逐标的覆盖字段：空字典兼容口径。
    legacy = load_corporate_actions_ledger(_ledger(tmp_path))
    assert legacy.coverage_by_symbol == {}
    # 有逐标的字段：解析为 ISO 日期。
    path = _ledger(tmp_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["coverage_by_symbol"] = {"512400.SH": "2026-12-01", "159330.SZ": "2026-12-02"}
    path.write_text(json.dumps(payload), encoding="utf-8")
    ledger = load_corporate_actions_ledger(path)
    assert ledger.coverage_by_symbol == {"512400.SH": "2026-12-01", "159330.SZ": "2026-12-02"}
    write_json(tmp_path / "bad.json", {
        "schema_version": "2.0.0", "as_of": "2026-12-02",
        "cash_dividends_by_symbol": {}, "splits_by_symbol": {},
        "coverage_by_symbol": {"512400.SH": "20261201"},
    })
    with pytest.raises(ValueError, match="coverage_by_symbol"):
        load_corporate_actions_ledger(tmp_path / "bad.json")


def test_resolve_coverage_uses_earliest_needed_symbol_or_none():
    from src.data_loader import CorporateActionsLedger

    ledger = CorporateActionsLedger(
        schema_version="2.0.0", as_of="2026-12-02",
        coverage_by_symbol={},
        cash_dividends_by_symbol={}, splits_by_symbol={}, unverified_events=[],
    )
    # 旧台账无逐标的字段：沿用全局 as_of 兼容口径。
    assert resolve_coverage_as_of(ledger, ["159330.SZ", "512400.SH"]) == "2026-12-02"
    covered = CorporateActionsLedger(
        schema_version="2.0.0", as_of="2026-12-02",
        coverage_by_symbol={"159330.SZ": "2026-12-02", "512400.SH": "2026-12-01"},
        cash_dividends_by_symbol={}, splits_by_symbol={}, unverified_events=[],
    )
    # 取本标的与基准两者较早的真实覆盖截止日。
    assert resolve_coverage_as_of(covered, ["159330.SZ", "512400.SH"]) == "2026-12-01"
    partial = CorporateActionsLedger(
        schema_version="2.0.0", as_of="2026-12-02",
        coverage_by_symbol={"159330.SZ": "2026-12-02"},
        cash_dividends_by_symbol={}, splits_by_symbol={}, unverified_events=[],
    )
    # 已有逐标的字段但所需标的缺失：不以全局日期冒充覆盖。
    assert resolve_coverage_as_of(partial, ["159330.SZ", "512400.SH"]) is None


def test_gate_blocks_when_needed_symbol_coverage_missing() -> None:
    gate = assess_corporate_actions_gate(None, "2026-12-02", [])
    assert not gate["allowed"]
    assert any("逐标的" in reason for reason in gate["reasons"])


def _bundle_env(tmp_path: Path, ledger_payload: dict) -> Path:
    """Minimal synthetic bundle environment for load_market_bundle metadata checks."""
    benchmark, symbol = "159330.SZ", "512880.SH"
    dates = ["2026-12-01", "2026-12-02"]
    for sym in (benchmark, symbol):
        sym_dir = tmp_path / "tdx" / sym
        sym_dir.mkdir(parents=True, exist_ok=True)
        (sym_dir / "20261202_150000.csv").write_text(
            "date,open,high,low,close,amount,volume\n"
            + "".join(f"{d},1.0,1.1,0.9,1.0,100,100\n" for d in dates),
            encoding="utf-8",
        )
    (tmp_path / "cal").mkdir(exist_ok=True)
    (tmp_path / "cal" / "20261202_120000.csv").write_text(
        "calendar_date,is_trading_day\n2026-12-01,1\n2026-12-02,1\n",
        encoding="utf-8",
    )
    write_json(tmp_path / "regime.json", {"schema_version": "3.0.0", "records_by_symbol": {}})
    write_json(tmp_path / "ledger.json", ledger_payload)
    write_json(
        tmp_path / "sim_config.json",
        {
            "benchmark": benchmark,
            "upstream_paths": {
                "tdx_daily_dir": str(tmp_path / "tdx"),
                "trade_calendar_dir": str(tmp_path / "cal"),
                "corporate_actions_ledger_file": str(tmp_path / "ledger.json"),
                "regime_history_file": str(tmp_path / "regime.json"),
                "watchlist_file": str(tmp_path / "watchlist.json"),
            },
            "account_defaults": {
                "initial_capital": 100000.0, "lot_size": 100,
                "commission_rate": 0.00005, "min_commission": 0.1,
                "stamp_duty_rate": 0.0, "dividend_reinvest": True,
            },
            "strategies": {},
        },
    )
    return tmp_path / "sim_config.json"


def _ledger_payload(coverage=None, provisional_for=None) -> dict:
    payload = {
        "schema_version": "2.0.0",
        "as_of": "2026-12-02",
        "cash_dividends_by_symbol": {"159330.SZ": [], "512880.SH": []},
        "splits_by_symbol": {"159330.SZ": [], "512880.SH": []},
    }
    if coverage is not None:
        payload["coverage_by_symbol"] = coverage
    if provisional_for is not None:
        payload["splits_by_symbol"][provisional_for] = [
            {"effective_date": "2026-12-01", "factor": 2.0,
             "event_status": "PROVISIONAL", "source_class": "manual"}
        ]
    return payload


def test_bundle_gate_uses_per_symbol_coverage_for_needed_symbols(tmp_path: Path) -> None:
    # 所需标的覆盖 12-01、全局 as_of 12-02：有效覆盖取较早的 12-01。
    config_path = _bundle_env(
        tmp_path,
        _ledger_payload(coverage={"512880.SH": "2026-12-01", "159330.SZ": "2026-12-02"}),
    )
    bundle = load_market_bundle(config_path, "512880.SH")
    assert bundle.metadata["corporate_actions_as_of"] == "2026-12-01"
    assert bundle.metadata["corporate_actions_ledger_as_of"] == "2026-12-02"
    gate = assess_corporate_actions_gate(
        bundle.metadata["corporate_actions_as_of"], "2026-12-02",
        bundle.metadata["unverified_corporate_action_events"],
    )
    assert not gate["allowed"], "12-02 不能在覆盖仅到 12-01 时记账"

    # 逐标的字段缺基准：不以全局日期冒充覆盖。
    config_path = _bundle_env(
        tmp_path, _ledger_payload(coverage={"512880.SH": "2026-12-02"}),
    )
    bundle = load_market_bundle(config_path, "512880.SH")
    assert bundle.metadata["corporate_actions_as_of"] is None
    gate = assess_corporate_actions_gate(
        bundle.metadata["corporate_actions_as_of"], "2026-12-02", [],
    )
    assert not gate["allowed"]

    # 无逐标的字段：沿用全局 as_of 兼容口径。
    config_path = _bundle_env(tmp_path, _ledger_payload())
    bundle = load_market_bundle(config_path, "512880.SH")
    assert bundle.metadata["corporate_actions_as_of"] == "2026-12-02"


def test_bundle_unverified_events_filtered_to_needed_symbols(tmp_path: Path) -> None:
    # 其他标的（如 archived 512400.SH）的未确认权益事件不阻断本标的。
    config_path = _bundle_env(
        tmp_path,
        {
            "schema_version": "2.0.0",
            "as_of": "2026-12-02",
            "cash_dividends_by_symbol": {
                "159330.SZ": [], "512880.SH": [], "512400.SH": [],
            },
            "splits_by_symbol": {
                "159330.SZ": [], "512880.SH": [], "512400.SH": [
                    {"effective_date": "2026-12-01", "factor": 2.0,
                     "event_status": "PROVISIONAL", "source_class": "manual"}
                ],
            },
        },
    )
    bundle = load_market_bundle(config_path, "512880.SH")
    assert bundle.metadata["unverified_corporate_action_events"] == [], (
        "只保留本标的与基准的未确认权益事件"
    )
    gate = assess_corporate_actions_gate(
        bundle.metadata["corporate_actions_as_of"], "2026-12-02",
        bundle.metadata["unverified_corporate_action_events"],
    )
    assert gate["allowed"]


# ---------------------------------------------------------------- market data


def test_tdx_latest_batch_deduplicates_and_validates_dates(tmp_path: Path) -> None:
    symbol_dir = tmp_path / "512880.SH"
    symbol_dir.mkdir()
    (symbol_dir / "20261201_100000.csv").write_text(
        "date,open,high,low,close,amount,volume\n"
        "2026-11-30,1.0,1.1,0.9,1.0,100,100\n"
        "2026-12-01,1.0,1.1,0.9,1.0,100,100\n"
        "2026-12-01,1.2,1.3,1.1,1.2,200,200\n",
        encoding="utf-8",
    )
    (symbol_dir / "notes.txt").write_text("ignore me", encoding="utf-8")
    frame = load_tdx_daily(tmp_path, "512880.SH")
    assert list(frame["date"]) == ["2026-11-30", "2026-12-01"]
    assert frame["close"].iloc[-1] == 1.2


def test_forward_adjustment_applies_split_and_dividend_without_mutation() -> None:
    raw = pd.DataFrame(
        {
            "date": ["2026-01-01", "2026-01-02", "2026-01-05"],
            "open": [10.0, 10.0, 10.0], "high": [11.0, 11.0, 11.0],
            "low": [9.0, 9.0, 9.0], "close": [10.0, 10.0, 10.0],
            "amount": [1, 1, 1], "volume": [1, 1, 1],
        }
    )
    adjusted = build_forward_adjusted_daily(
        raw,
        split_events=[{"effective_date": "2026-01-05", "factor": 2.0}],
        dividend_events={"2026-01-02": 0.5},
        cutoff_date="2026-01-05",
    )
    # 除权日(01-02)之前的价格被前复权因子放大；最新一日 adj_factor == 1。
    assert adjusted["close"].iloc[0] == pytest.approx(10.0 * 2.0 * 0.95)
    assert adjusted["close"].iloc[1] == pytest.approx(10.0 * 2.0)
    assert adjusted["close"].iloc[2] == pytest.approx(10.0)
    assert raw["close"].iloc[0] == 10.0


def test_bs01_calendar_loader_filters_trading_days(tmp_path: Path) -> None:
    directory = tmp_path / "cal"
    directory.mkdir()
    (directory / "20261201_120000.csv").write_text(
        "calendar_date,is_trading_day\n"
        "2026-11-27,1\n2026-11-28,0\n2026-11-29,0\n2026-11-30,1\n",
        encoding="utf-8",
    )
    dates = load_trade_calendar(directory)
    assert dates == ["2026-11-27", "2026-11-30"]
    dates = load_trade_calendar(directory, start_date="2026-11-30")
    assert dates == ["2026-11-30"]


def test_real_market_bundle_loads_single_symbol_plus_benchmark() -> None:
    config_path = REPO_ROOT / "project_content" / "config" / "sim_config.upgrade_test.json"
    if not config_path.is_file():
        pytest.skip("本地 sim_config.upgrade_test.json 不存在（不入库的本机测试配置）")
    bundle = load_market_bundle(config_path, "518600.SH")
    assert bundle.symbol == "518600.SH"
    assert bundle.benchmark == "159330.SZ"
    assert set(bundle.bars) == {"159330.SZ", "518600.SH"}
    assert bundle.metadata["data_end_date"] >= "2026-12-02"
    assert bundle.regime_history.regime_for("518600.SH", "2026-12-02") == "TRANSITION"
    with pytest.raises(ValueError, match="must differ"):
        load_market_bundle(config_path, "159330.SZ")
