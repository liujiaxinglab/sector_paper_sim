"""Read-only connectivity checks against the real isolated upgrade-test sources."""

from __future__ import annotations

import hashlib
from pathlib import Path
import re

import pytest

from src.data_loader import (
    REPO_ROOT,
    load_corporate_actions_ledger,
    load_market_bundle,
    load_regime_history,
    load_sim_config,
    load_tdx_daily,
    load_trade_calendar,
    load_watchlist,
)

UPGRADE_TEST_CONFIG = REPO_ROOT / "project_content" / "config" / "sim_config.upgrade_test.json"
ALL_SYMBOLS = [
    "159330.SZ",
    "512400.SH",
    "510720.SH",
    "159622.SZ",
    "515790.SH",
    "512480.SH",
    "512880.SH",
    "518600.SH",
    "513400.SH",
    "159915.SZ",
]


def _file_signature(path: Path) -> tuple[int, int]:
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns


def _upgrade_config():
    if not UPGRADE_TEST_CONFIG.is_file():
        pytest.skip("本地 sim_config.upgrade_test.json 不存在（不入库的本机测试配置）")
    return load_sim_config(UPGRADE_TEST_CONFIG)


def test_upgrade_test_config_points_to_existing_readonly_sources() -> None:
    config = _upgrade_config()
    upstream = config["upstream_paths"]
    for key in (
        "tdx_daily_dir", "trade_calendar_dir",
        "corporate_actions_ledger_file", "regime_history_file", "watchlist_file",
    ):
        assert Path(upstream[key]).exists(), f"{key} 不存在: {upstream[key]}"
    assert config["configs_dir"].startswith("D:\\Temp\\QuantData_upgrade_test")
    assert config["output_dir"].startswith("D:\\Temp\\QuantData_upgrade_test")
    assert config["archive_dir"].startswith("D:\\Temp\\QuantData_upgrade_test")
    assert config["account_defaults"]["commission_rate"] == pytest.approx(0.00005)


def test_upgrade_watchlist_covers_nine_active_plus_benchmark() -> None:
    config = _upgrade_config()
    watchlist = load_watchlist(config["upstream_paths"]["watchlist_file"])
    assert watchlist["benchmark"] == "159330.SZ"
    assert set(watchlist["active"]) == set(ALL_SYMBOLS) - {"159330.SZ"}
    assert watchlist["symbols"]["159915.SZ"]["trade_ticker"] == "159205.SZ"


def test_upgrade_regime_history_is_schema_300() -> None:
    config = _upgrade_config()
    history = load_regime_history(config["upstream_paths"]["regime_history_file"])
    assert history.schema_version == "3.0.0"
    # 旧六只在台账内有记录，新三只默认 TRANSITION。
    assert history.regime_for("515790.SH", "2026-12-02") == "TRAP_OFF"
    assert history.regime_for("518600.SH", "2026-12-02") == "TRANSITION"


def test_upgrade_calendar_and_ledger_cover_target_day() -> None:
    config = _upgrade_config()
    dates = load_trade_calendar(config["upstream_paths"]["trade_calendar_dir"])
    assert "2026-12-02" in dates
    ledger = load_corporate_actions_ledger(config["upstream_paths"]["corporate_actions_ledger_file"])
    assert ledger.as_of >= "2026-12-02"
    for symbol in ALL_SYMBOLS:
        assert symbol in ledger.cash_dividends_by_symbol
        assert symbol in ledger.splits_by_symbol


def test_loading_bundle_does_not_modify_upstream_files() -> None:
    config = _upgrade_config()
    upstream = config["upstream_paths"]
    watched = [
        Path(upstream["corporate_actions_ledger_file"]),
        Path(upstream["regime_history_file"]),
        Path(upstream["watchlist_file"]),
        Path(upstream["tdx_daily_dir"]) / "518600.SH",
        Path(upstream["tdx_daily_dir"]) / "159330.SZ",
    ]
    before = {path: _file_signature(path) for path in watched}
    bundle = load_market_bundle(config, "518600.SH")
    assert bundle.symbol == "518600.SH"
    after = {path: _file_signature(path) for path in watched}
    assert before == after, "上游只读文件不得被修改"


def test_real_ledger_512480_split_factor_present() -> None:
    config = _upgrade_config()
    ledger = load_corporate_actions_ledger(config["upstream_paths"]["corporate_actions_ledger_file"])
    splits = ledger.splits_by_symbol["512480.SH"]
    assert splits, "512480.SH 应有台账拆分事件"
    for event in splits:
        assert re.fullmatch(r"[0-9a-f]{64}", event["source_pdf_sha256"])
    ledger_path = Path(config["upstream_paths"]["corporate_actions_ledger_file"])
    quantdata_root = ledger_path
    for _ in range(6):
        quantdata_root = quantdata_root.parent
        probe = quantdata_root / splits[0]["source_pdf"]
        if probe.is_file():
            break
    for event in splits[:2]:
        source = quantdata_root / event["source_pdf"]
        assert source.is_file(), f"缺少证据文件: {source}"
        assert hashlib.sha256(source.read_bytes()).hexdigest() == event["source_pdf_sha256"]


def test_real_tdx_batches_cover_nine_active_symbols_through_target() -> None:
    config = _upgrade_config()
    tdx_dir = config["upstream_paths"]["tdx_daily_dir"]
    for symbol in ALL_SYMBOLS:
        frame = load_tdx_daily(tdx_dir, symbol)
        assert str(frame["date"].iloc[-1]) >= "2026-12-02", f"{symbol} 日线未覆盖目标日"
        assert frame["close"].iloc[-1] > 0
