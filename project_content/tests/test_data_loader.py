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
    load_duckdb_corporate_actions,
    load_duckdb_daily,
    load_market_bundle,
    load_regime_history,
    load_sim_config,
    load_symbol_config,
    load_tdx_daily,
    load_trade_calendar,
    load_trade_calendar_from_config,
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


# ---------------------------------------------------------------- duckdb source (7t05a)

DUCKDB_DATES = ["2026-12-01", "2026-12-02", "2026-12-03"]


def _create_duckdb(db_path: Path, *, symbols=("159330.SZ", "512880.SH"), dates=DUCKDB_DATES,
                   extra_etf_rows=(), create_etf_table=True, create_cal_table=True,
                   cal_rows=None, adj_by_symbol=None, div_rows=(),
                   create_adj_table=True, create_div_table=True) -> Path:
    """Build a minimal QuantDataDB-like .duckdb fixture in tmp_path (never the real DB)."""
    import duckdb

    db_path.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(db_path)) as con:
        con.execute("CREATE SCHEMA IF NOT EXISTS core")
        if create_etf_table:
            con.execute(
                "CREATE TABLE core.etf_daily ("
                "trade_date VARCHAR, ts_code VARCHAR, open DOUBLE, high DOUBLE, "
                "low DOUBLE, close DOUBLE, vol_lot DOUBLE, amount_yuan DOUBLE)"
            )
            for sym in symbols:
                for i, d in enumerate(dates):
                    price = 1.0 + 0.1 * i
                    con.execute(
                        "INSERT INTO core.etf_daily VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                        [d, sym, price, price * 1.1, price * 0.9, price,
                         1234.0 + i, 50000.0 + i],
                    )
            for row in extra_etf_rows:
                con.execute("INSERT INTO core.etf_daily VALUES (?, ?, ?, ?, ?, ?, ?, ?)", list(row))
        if create_cal_table:
            con.execute(
                "CREATE TABLE core.trade_cal ("
                "exchange VARCHAR, cal_date VARCHAR, is_open BIGINT)"
            )
            rows = cal_rows if cal_rows is not None else [
                ("SSE", d, 1) for d in DUCKDB_DATES
            ] + [("SZSE", "2026-12-01", 1), ("SZSE", "2026-12-02", 0)]
            for row in rows:
                con.execute("INSERT INTO core.trade_cal VALUES (?, ?, ?)", list(row))
        if create_adj_table:
            con.execute(
                "CREATE TABLE core.etf_adj ("
                "trade_date VARCHAR, ts_code VARCHAR, adj_factor DOUBLE, source VARCHAR)"
            )
            adj_rows = []
            if adj_by_symbol is None:
                for sym in symbols:
                    for d in dates:
                        adj_rows.append((d, sym, 1.0, "test"))
            else:
                for sym, series in adj_by_symbol.items():
                    for d, adj in series:
                        adj_rows.append((str(d), sym, float(adj), "test"))
            for row in adj_rows:
                con.execute("INSERT INTO core.etf_adj VALUES (?, ?, ?, ?)", list(row))
        if create_div_table:
            con.execute(
                "CREATE TABLE core.etf_div ("
                "ts_code VARCHAR, ann_date VARCHAR, ex_date VARCHAR, pay_date VARCHAR, "
                "div_cash_yuan_per_unit DOUBLE, div_proc VARCHAR, source VARCHAR)"
            )
            for row in div_rows:
                con.execute("INSERT INTO core.etf_div VALUES (?, ?, ?, ?, ?, ?, ?)", list(row))
    return db_path


def _duckdb_bundle_env(tmp_path: Path, db_path: Path) -> Path:
    """sim_config.json for duckdb mode; tdx/calendar dirs and PDF ledger intentionally absent."""
    benchmark, symbol = "159330.SZ", "512880.SH"
    write_json(tmp_path / "regime.json", {"schema_version": "3.0.0", "records_by_symbol": {}})
    write_json(
        tmp_path / "sim_config.json",
        {
            "benchmark": benchmark,
            "market_data_source": "duckdb",
            "upstream_paths": {
                "quantdatadb_path": str(db_path),
                "tdx_daily_dir": str(tmp_path / "no_such_tdx"),
                "trade_calendar_dir": str(tmp_path / "no_such_cal"),
                "regime_history_file": str(tmp_path / "regime.json"),
                "watchlist_file": str(tmp_path / "watchlist.json"),
            },
            "account_defaults": {
                "initial_capital": 100000.0, "lot_size": 100,
                "commission_rate": 0.00005, "min_commission": 0.1,
                "stamp_duty_rate": 0.0, "dividend_reinvest": True,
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
    return tmp_path / "sim_config.json"


def test_duckdb_daily_maps_volume_amount_and_validates(tmp_path: Path) -> None:
    db_path = _create_duckdb(tmp_path / "market.duckdb")
    frame = load_duckdb_daily(db_path, "512880.SH")
    assert list(frame["date"]) == DUCKDB_DATES
    assert frame["volume"].tolist() == pytest.approx([1234.0 * 100, 1235.0 * 100, 1236.0 * 100])
    assert frame["amount"].tolist() == pytest.approx([50000.0, 50001.0, 50002.0])
    assert list(frame["open"]) == pytest.approx([1.0, 1.1, 1.2])

    # 非法数据必须报错（价格非正 / 量额非有限），绝不静默放行。
    bad_price = _create_duckdb(
        tmp_path / "bad_price.duckdb",
        extra_etf_rows=[("2026-12-03", "159330.SZ", 0.0, 1.0, 1.0, 1.0, 100.0, 100.0)],
    )
    with pytest.raises(ValueError, match="non-positive"):
        load_duckdb_daily(bad_price, "159330.SZ")
    bad_vol = _create_duckdb(
        tmp_path / "bad_vol.duckdb",
        extra_etf_rows=[("2026-12-03", "159330.SZ", 1.0, 1.0, 1.0, 1.0, None, 100.0)],
    )
    with pytest.raises(ValueError, match="NaN/non-finite.*volume"):
        load_duckdb_daily(bad_vol, "159330.SZ")

    # 库文件缺失 -> FileNotFoundError；标的缺失 -> ValueError。
    with pytest.raises(FileNotFoundError):
        load_duckdb_daily(tmp_path / "missing.duckdb", "512880.SH")
    with pytest.raises(ValueError, match="no data rows"):
        load_duckdb_daily(db_path, "999999.SH")


def test_duckdb_trade_calendar_filters_sse_and_rejects_gaps(tmp_path: Path) -> None:
    db_path = _create_duckdb(tmp_path / "market.duckdb")
    dates, label, all_rows = None, None, None
    from src.data_loader import _read_duckdb_trade_calendar
    dates, label, all_rows = _read_duckdb_trade_calendar(db_path)
    assert dates == DUCKDB_DATES  # SZSE 行被 exchange='SSE' 过滤
    assert "core.trade_cal" in label
    trading = load_trade_calendar_from_config(
        {"market_data_source": "duckdb",
         "upstream_paths": {"quantdatadb_path": str(db_path)}}
    )
    assert trading == DUCKDB_DATES

    # 断档日历必须报错。
    gapped = _create_duckdb(
        tmp_path / "gapped.duckdb",
        cal_rows=[("SSE", "2026-12-01", 1), ("SSE", "2026-12-03", 1)],
    )
    with pytest.raises(ValueError, match="gaps"):
        load_trade_calendar_from_config(
            {"market_data_source": "duckdb",
             "upstream_paths": {"quantdatadb_path": str(gapped)}}
        )
    # 非法 is_open 必须报错。
    bad_flag = _create_duckdb(
        tmp_path / "bad_flag.duckdb",
        cal_rows=[("SSE", d, 1) for d in DUCKDB_DATES] + [("SSE", "2026-12-04", 2)],
    )
    with pytest.raises(ValueError, match="is_open"):
        load_trade_calendar_from_config(
            {"market_data_source": "duckdb",
             "upstream_paths": {"quantdatadb_path": str(bad_flag)}}
        )


def test_duckdb_mode_works_without_tdx_cold_backup_dirs(tmp_path: Path) -> None:
    # tdx_daily_dir / trade_calendar_dir 指向不存在目录：duckdb 模式不受影响。
    db_path = _create_duckdb(tmp_path / "market.duckdb")
    config_path = _duckdb_bundle_env(tmp_path, db_path)
    config = load_sim_config(config_path)
    assert config["market_data_source"] == "duckdb"
    bundle = load_market_bundle(config_path, "512880.SH")
    assert set(bundle.bars) == {"159330.SZ", "512880.SH"}
    assert bundle.metadata["calendar_file"] == f"duckdb:{db_path}#core.trade_cal"
    assert bundle.metadata["source_files"] == {
        sym: f"duckdb:{db_path}#core.etf_daily" for sym in ("159330.SZ", "512880.SH")
    }
    assert bundle.authoritative_trading_dates == DUCKDB_DATES


def test_duckdb_mode_never_falls_back_to_tdx(tmp_path: Path) -> None:
    # 同时存在完好的 TDX/BS-01 目录，但 duckdb 侧出问题必须直接报错，绝不回退。
    config_path = _bundle_env(tmp_path, _ledger_payload())  # 完好 TDX + BS-01 环境
    payload = json.loads(config_path.read_text(encoding="utf-8"))

    def with_db(db_value: Path) -> dict:
        cfg = json.loads(json.dumps(payload))
        cfg["market_data_source"] = "duckdb"
        cfg["upstream_paths"]["quantdatadb_path"] = str(db_value)
        return cfg

    # (a) 库文件缺失
    cfg = load_sim_config(_rewrite_config(tmp_path, with_db(tmp_path / "missing.duckdb")))
    with pytest.raises(FileNotFoundError):
        load_market_bundle(cfg, "512880.SH")
    with pytest.raises(FileNotFoundError):
        load_trade_calendar_from_config(cfg)

    # (b) 库文件存在但缺表
    empty_db = _create_duckdb(
        tmp_path / "no_tables.duckdb",
        create_etf_table=False, create_cal_table=False,
    )
    cfg = load_sim_config(_rewrite_config(tmp_path, with_db(empty_db)))
    with pytest.raises(ValueError, match="core.etf_daily"):
        load_market_bundle(cfg, "512880.SH")
    with pytest.raises(ValueError, match="core.trade_cal"):
        load_trade_calendar_from_config(cfg)

    # (c) 表存在但缺标的
    partial_db = _create_duckdb(
        tmp_path / "partial.duckdb", symbols=("159330.SZ",),
    )
    cfg = load_sim_config(_rewrite_config(tmp_path, with_db(partial_db)))
    with pytest.raises(ValueError, match="no data rows"):
        load_market_bundle(cfg, "512880.SH")


def _rewrite_config(tmp_path: Path, config: dict) -> Path:
    path = tmp_path / "rewritten_sim_config.json"
    write_json(path, config)
    return path


def test_invalid_market_data_source_and_missing_db_path_raise(tmp_path: Path) -> None:
    base = {
        "benchmark": "159330.SZ",
        "upstream_paths": {
            "quantdatadb_path": "",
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
    }

    # 非法 market_data_source 立刻抛 ValueError。
    bad_source = dict(base, market_data_source="csv")
    with pytest.raises(ValueError, match="market_data_source"):
        load_market_bundle(bad_source, "512880.SH")

    # duckdb 模式下 quantdatadb_path 缺失或为空字符串必须抛 ValueError。
    with pytest.raises(ValueError, match="quantdatadb_path"):
        load_sim_config(_write_cfg(tmp_path, dict(base, market_data_source="duckdb")))
    with pytest.raises(ValueError, match="quantdatadb_path"):
        load_sim_config(_write_cfg(
            tmp_path,
            dict(base, market_data_source="duckdb",
                 upstream_paths={**base["upstream_paths"], "quantdatadb_path": "  "}),
        ))

    # tdx 模式仍要求 tdx_daily_dir / trade_calendar_dir 必填。
    with pytest.raises(ValueError, match="tdx_daily_dir"):
        load_sim_config(_write_cfg(tmp_path, dict(
            base, market_data_source="tdx",
            upstream_paths={
                k: v for k, v in base["upstream_paths"].items() if k != "quantdatadb_path"
            },
        )))


def _write_cfg(tmp_path: Path, config: dict) -> Path:
    path = tmp_path / "cfg.json"
    write_json(path, config)
    return path


def test_missing_market_data_source_defaults_to_tdx(tmp_path: Path) -> None:
    # 省略 market_data_source：默认走 tdx（兼容既有测试与旧配置）。
    config = load_sim_config(_bundle_env(tmp_path, _ledger_payload()))
    assert config["market_data_source"] == "tdx"
    bundle = load_market_bundle(_bundle_env(tmp_path, _ledger_payload()), "512880.SH")
    assert bundle.bars["512880.SH"].attrs.get("source_csv", "").endswith(".csv")
    dates = load_trade_calendar_from_config(config)
    assert dates == ["2026-12-01", "2026-12-02"]


# ------------------------------------------------- duckdb equity events (精准版方案 B)


def test_duckdb_mode_runs_without_corporate_actions_ledger_file(tmp_path: Path) -> None:
    """duckdb 模式：配置文件与磁盘均无 PDF 台账，权益事件全部来自 core.etf_adj/etf_div。"""
    db_path = _create_duckdb(
        tmp_path / "market.duckdb",
        div_rows=[("512880.SH", None, "2026-12-02", None, 0.02, "实施", "test")],
    )
    config_path = _duckdb_bundle_env(tmp_path, db_path)
    assert not (tmp_path / "ledger.json").exists()

    config = load_sim_config(config_path)  # duckdb 模式 ledger_file 可省略
    assert "corporate_actions_ledger_file" not in config["upstream_paths"]

    bundle = load_market_bundle(config_path, "512880.SH")
    assert bundle.metadata["corporate_actions_source"] == "duckdb:core.etf_adj+core.etf_div"
    assert bundle.metadata["corporate_actions_coverage_by_symbol"] == {
        "159330.SZ": "2026-12-03", "512880.SH": "2026-12-03",
    }
    assert bundle.metadata["corporate_actions_as_of"] == "2026-12-03"
    assert bundle.dividends["512880.SH"] == {"2026-12-02": pytest.approx(0.02)}
    assert bundle.splits["512880.SH"] == []
    assert bundle.metadata["unverified_corporate_action_events"] == []

    # 前复权：除息日 12-02 前收 1.0、分红 0.02 -> factor 0.98
    adj = bundle.adjusted_bars["512880.SH"]
    # 前复权只回改除息日之前的价格，最新价与原始价一致（adj_factor 回到 1.0）
    assert adj["close"].tolist() == pytest.approx([0.98, 1.1, 1.2])
    assert adj["adj_factor"].tolist() == pytest.approx([0.98, 1.0, 1.0])

    gate = assess_corporate_actions_gate(
        bundle.metadata["corporate_actions_as_of"], "2026-12-03",
        bundle.metadata["unverified_corporate_action_events"],
    )
    assert gate["allowed"]


def test_duckdb_equity_coverage_lag_blocks_gate(tmp_path: Path) -> None:
    """core.etf_adj 最大日期落后于目标日 -> 门禁拦截（不以日线/全局日期冒充覆盖）。"""
    db_path = _create_duckdb(
        tmp_path / "lag.duckdb",
        adj_by_symbol={
            "159330.SZ": [(d, 1.0) for d in DUCKDB_DATES[:2]],
            "512880.SH": [(d, 1.0) for d in DUCKDB_DATES[:2]],
        },
    )
    config_path = _duckdb_bundle_env(tmp_path, db_path)
    bundle = load_market_bundle(config_path, "512880.SH")
    assert bundle.metadata["corporate_actions_coverage_by_symbol"] == {
        "159330.SZ": "2026-12-02", "512880.SH": "2026-12-02",
    }
    assert bundle.metadata["corporate_actions_as_of"] == "2026-12-02"

    gate = assess_corporate_actions_gate(
        bundle.metadata["corporate_actions_as_of"], "2026-12-03", [],
    )
    assert not gate["allowed"]
    assert "2026-12-02" in " ".join(gate["reasons"])

    # 任一标的在 core.etf_adj 无记录 -> 覆盖缺失 -> 拦截
    no_adj_db = _create_duckdb(
        tmp_path / "no_adj.duckdb", create_adj_table=False,
    )
    no_adj_bundle = load_market_bundle(_duckdb_bundle_env(tmp_path, no_adj_db), "512880.SH")
    assert no_adj_bundle.metadata["corporate_actions_coverage_by_symbol"] == {}
    assert no_adj_bundle.metadata["corporate_actions_as_of"] is None
    assert no_adj_bundle.metadata["corporate_actions_ledger_as_of"] is None
    gate_missing = assess_corporate_actions_gate(
        no_adj_bundle.metadata["corporate_actions_as_of"], "2026-12-03", [],
    )
    assert not gate_missing["allowed"]


def test_duckdb_equity_events_apply_split_and_dividend_to_engine(tmp_path: Path) -> None:
    """core.etf_adj 非分红跳变 -> 持仓份额拆分；core.etf_div -> 现金分红派发（端到端引擎）。"""
    from src.engine import SimulationEngine

    dates = pd.bdate_range(end="2026-12-04", periods=64).strftime("%Y-%m-%d").tolist()
    start_day, split_day, div_day = dates[-3], dates[-2], dates[-1]
    rows = []
    for d in dates:
        close = 0.5 if d >= split_day else 1.0
        rows.append((d, "512880.SH", close, close * 1.01, close * 0.99, close, 1000.0, 50000.0))
        rows.append((d, "159330.SZ", 1.0, 1.01, 0.99, 1.0, 1000.0, 50000.0))
    adj = {
        # 1 拆 2：adj 1.0 -> 2.0；除息日 adj 再按分红比例跳变（不得计为拆分）
        "512880.SH": [
            (d, 1.0 if d < split_day else (2.0 if d < div_day else 2.0 / (1.0 - 0.05 / 0.5)))
            for d in dates
        ],
        "159330.SZ": [(d, 1.0) for d in dates],
    }
    db_path = _create_duckdb(
        tmp_path / "engine.duckdb",
        symbols=(),
        dates=dates,
        extra_etf_rows=rows,
        cal_rows=[
            ("SSE", dt.strftime("%Y-%m-%d"), 1 if dt.weekday() < 5 else 0)
            for dt in pd.date_range(dates[0], dates[-1], freq="D")
        ],
        adj_by_symbol=adj,
        div_rows=[("512880.SH", None, div_day, None, 0.05, "实施", "test")],
    )
    config_path = _duckdb_bundle_env(tmp_path, db_path)
    bundle = load_market_bundle(config_path, "512880.SH")

    assert [(e["effective_date"], e["factor"]) for e in bundle.splits["512880.SH"]] == [
        (split_day, pytest.approx(0.5))
    ]
    assert bundle.dividends["512880.SH"] == {div_day: pytest.approx(0.05)}

    # 前复权连续：拆分/除息之前 1.0*0.5*0.9=0.45，拆分后原始 0.5*0.9=0.45，
    # 除息日当日恢复原始价 0.5（adj_factor=1.0，与最新价可比）
    adj_bars = bundle.adjusted_bars["512880.SH"]
    by_date = dict(zip(adj_bars["date"].astype(str), adj_bars["close"]))
    assert by_date[dates[-4]] == pytest.approx(0.45)
    assert by_date[split_day] == pytest.approx(0.45)
    assert by_date[div_day] == pytest.approx(0.5)

    symbol_config = {
        "ticker": "512880.SH", "start_date": start_day,
        "initial_capital": 100000.0, "lot_size": 100,
        "commission_rate": 0.00005, "min_commission": 0.1,
        "stamp_duty_rate": 0.0, "dividend_reinvest": True,
    }
    engine = SimulationEngine(bundle, start_date=start_day, symbol_config=symbol_config)
    engine.step_day(start_day)
    before = engine.accounts["C"].get_shares("512880.SH")
    assert before > 0

    split_result = engine.step_day(split_day)
    split_events_c = [
        e for e in split_result["events"]
        if e["event_type"] == "SPLIT" and e["account"] == "C"
    ]
    assert split_events_c, "拆分日必须登记 SPLIT 事件"
    assert split_events_c[0]["factor"] == pytest.approx(0.5)
    assert split_events_c[0]["old_shares"] == before
    assert split_events_c[0]["new_shares"] == round(before / 0.5)
    after = engine.accounts["C"].get_shares("512880.SH")
    assert after == round(before / 0.5)

    div_result = engine.step_day(div_day)
    div_events_c = [
        e for e in div_result["events"]
        if e["event_type"] == "DIVIDEND_CASH" and e["account"] == "C"
    ]
    assert div_events_c, "除息日必须派发现金分红"
    assert div_events_c[0]["cash_per_unit"] == pytest.approx(0.05)
    assert div_events_c[0]["div_cash"] == pytest.approx(after * 0.05)
    assert div_result["accounts"]["C"]["dividend_cash"] == pytest.approx(after * 0.05)


def test_duckdb_dividend_excludes_non_implemented_div_proc(tmp_path: Path) -> None:
    """core.etf_div 仅提取 div_proc='实施' 的行；预案行不得计入或与实施行重复累加。"""
    db_path = _create_duckdb(
        tmp_path / "div_proc.duckdb",
        div_rows=[
            ("512880.SH", None, "2026-12-02", None, 0.02, "实施", "test"),
            ("512880.SH", None, "2026-12-02", None, 0.50, "预案", "test"),
            ("512880.SH", None, "2026-12-03", None, 0.30, "预案", "test"),
        ],
    )
    ledger = load_duckdb_corporate_actions(db_path, ["512880.SH", "159330.SZ"])
    divs = ledger.cash_dividends_by_symbol["512880.SH"]
    assert len(divs) == 1
    assert divs[0]["ex_date"] == "2026-12-02"
    assert divs[0]["cash_per_unit"] == pytest.approx(0.02)
    assert ledger.splits_by_symbol["512880.SH"] == []
    assert ledger.cash_dividends_by_symbol["159330.SZ"] == []
