"""Read-only upstream data loading and trading calendar alignment for sector_paper_sim (V4).

All upstream access in this module is strictly read-only: QuantData artifacts and
sector_radar files are never mutated here. Runtime directories (configs_dir /
output_dir / archive_dir) are resolved from sim_config but only ever read.

V4 单标模拟口径：watchlist.json 是唯一启停依据（status），路由消费 sector_radar
schema 3.0.0 单一路由台账（records_by_symbol {date,state,reason}，无记录默认
TRANSITION）。缺行情不以旧价格推进（由调用方按标的行情截止日截断）。
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from datetime import date
import json
import math
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SIM_CONFIG_PATH = REPO_ROOT / "project_content" / "config" / "sim_config.json"

TDX_BATCH_CSV_PATTERN = re.compile(r"^\d{8}_\d{6}\.csv$")
TRADE_CALENDAR_CSV_PATTERN = re.compile(r"^\d{8}_\d{6}\.csv$")
ISO_DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
CORPORATE_ACTIONS_SCHEMA_VERSION = "2.0.0"
REGIME_HISTORY_SCHEMA_VERSION = "3.0.0"
ROUTABLE_REGIMES: frozenset[str] = frozenset(
    {"TREND_UP", "RANGE_GRID", "TRANSITION", "TRAP_OFF", "UNRATED"}
)
WATCHLIST_STATUSES: frozenset[str] = frozenset({"active", "watch", "archived"})

TDX_REQUIRED_COLUMNS: tuple[str, ...] = (
    "date",
    "open",
    "high",
    "low",
    "close",
    "amount",
    "volume",
)
TDX_PRICE_COLUMNS: tuple[str, ...] = ("open", "high", "low", "close")
TDX_NUMERIC_COLUMNS: tuple[str, ...] = (
    "open",
    "high",
    "low",
    "close",
    "amount",
    "volume",
)


def _read_json_object(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"{label} not found: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {label} ({path}): {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Expected top-level JSON object in {label}: {path}")
    return payload


def _normalize_iso_date(raw_value: Any, label: str) -> str:
    if not isinstance(raw_value, str):
        raise ValueError(f"{label} must be a YYYY-MM-DD string, got {raw_value!r}")
    text = raw_value.strip()
    if not ISO_DATE_PATTERN.match(text):
        raise ValueError(f"{label} must match YYYY-MM-DD, got {raw_value!r}")
    try:
        parsed = date.fromisoformat(text)
    except ValueError as exc:
        raise ValueError(f"{label} is not a valid calendar date: {raw_value!r}") from exc
    return parsed.isoformat()


def _parse_positive_float(raw_value: Any, label: str) -> float:
    if isinstance(raw_value, bool) or raw_value in (None, ""):
        raise ValueError(f"{label} must be a positive number, got {raw_value!r}")
    try:
        value = float(raw_value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} is not a valid number: {raw_value!r}") from exc
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{label} must be finite and > 0, got {raw_value!r}")
    return value


def _infer_repo_root(config_path: Path) -> Path:
    resolved = config_path.resolve()
    if (
        len(resolved.parents) >= 3
        and resolved.parent.name == "config"
        and resolved.parents[1].name == "project_content"
    ):
        return resolved.parents[2]
    return resolved.parent


def resolve_config_path(base_root: Path, raw_path: str | Path) -> Path:
    """Resolve an absolute or repo/config-relative path without depending on cwd."""
    path = Path(raw_path).expanduser()
    return path if path.is_absolute() else (base_root / path).resolve()


def _validate_sim_config(
    config: Mapping[str, Any],
    source_label: str,
    *,
    base_root: Path | None = None,
) -> dict[str, Any]:
    required_top_keys = (
        "upstream_paths",
        "account_defaults",
        "strategies",
    )
    for key in required_top_keys:
        if key not in config:
            raise ValueError(f"Missing required config key '{key}' in {source_label}")

    upstream = config["upstream_paths"]
    if not isinstance(upstream, Mapping):
        raise ValueError(f"'upstream_paths' must be a JSON object in {source_label}")

    market_data_source = config.get("market_data_source", "tdx")
    if market_data_source not in ("tdx", "duckdb"):
        raise ValueError(
            f"'market_data_source' must be 'tdx' or 'duckdb' in {source_label}, "
            f"got {market_data_source!r}"
        )

    resolved_base = base_root or REPO_ROOT
    resolved_upstream = dict(upstream)
    for key in (
        "regime_history_file",
        "watchlist_file",
    ):
        val = upstream.get(key)
        if not isinstance(val, str) or not val.strip():
            raise ValueError(
                f"'upstream_paths.{key}' must be a non-empty string in {source_label}"
            )
        resolved_upstream[key] = str(resolve_config_path(resolved_base, val.strip()))

    # corporate_actions_ledger_file 仅在 tdx（冷备）模式必填；duckdb 模式权益事件改由
    # QuantDataDB core.etf_adj + core.etf_div 提取，该路径仅作冷备，提供则解析、省略不报错。
    ledger_val = upstream.get("corporate_actions_ledger_file")
    if ledger_val is None:
        if market_data_source == "tdx":
            raise ValueError(
                "'upstream_paths.corporate_actions_ledger_file' must be a non-empty string "
                f"in {source_label}"
            )
    else:
        if not isinstance(ledger_val, str) or not ledger_val.strip():
            raise ValueError(
                "'upstream_paths.corporate_actions_ledger_file' must be a non-empty string "
                f"in {source_label}"
            )
        resolved_upstream["corporate_actions_ledger_file"] = str(
            resolve_config_path(resolved_base, ledger_val.strip())
        )

    # tdx_daily_dir / trade_calendar_dir 仅在 tdx 模式必填；duckdb 模式下仅作冷备，
    # 提供则解析，省略不报错（指向不存在目录由实际读取路径决定，此处不做存在性校验）。
    for key in ("tdx_daily_dir", "trade_calendar_dir"):
        val = upstream.get(key)
        if val is None:
            if market_data_source == "tdx":
                raise ValueError(
                    f"'upstream_paths.{key}' must be a non-empty string in {source_label}"
                )
            continue
        if not isinstance(val, str) or not val.strip():
            raise ValueError(
                f"'upstream_paths.{key}' must be a non-empty string in {source_label}"
            )
        resolved_upstream[key] = str(resolve_config_path(resolved_base, val.strip()))

    if market_data_source == "duckdb":
        raw_db_path = upstream.get("quantdatadb_path")
        if not isinstance(raw_db_path, str) or not raw_db_path.strip():
            raise ValueError(
                "'upstream_paths.quantdatadb_path' must be a non-empty string when "
                f"market_data_source is 'duckdb' in {source_label}"
            )
        resolved_upstream["quantdatadb_path"] = str(
            resolve_config_path(resolved_base, raw_db_path.strip())
        )

    benchmark = config.get("benchmark")
    if not isinstance(benchmark, str) or not benchmark.strip():
        raise ValueError(f"'benchmark' must be a non-empty string in {source_label}")

    defaults = config["account_defaults"]
    if not isinstance(defaults, Mapping):
        raise ValueError(f"'account_defaults' must be a JSON object in {source_label}")
    for key in ("initial_capital", "commission_rate", "min_commission"):
        if key not in defaults:
            raise ValueError(f"Missing 'account_defaults.{key}' in {source_label}")
        _parse_positive_float(defaults[key], f"account_defaults.{key}")
    if "stamp_duty_rate" not in defaults:
        raise ValueError(f"Missing 'account_defaults.stamp_duty_rate' in {source_label}")
    stamp_duty = defaults["stamp_duty_rate"]
    if isinstance(stamp_duty, bool) or not isinstance(stamp_duty, (int, float)):
        raise ValueError(f"'account_defaults.stamp_duty_rate' must be a number in {source_label}")
    if not math.isfinite(float(stamp_duty)) or float(stamp_duty) < 0.0:
        raise ValueError(f"'account_defaults.stamp_duty_rate' must be finite and >= 0 in {source_label}")
    lot_size = defaults.get("lot_size")
    if type(lot_size) is not int or lot_size <= 0:
        raise ValueError(f"'account_defaults.lot_size' must be a positive integer in {source_label}")
    if not isinstance(defaults.get("dividend_reinvest"), bool):
        raise ValueError(f"'account_defaults.dividend_reinvest' must be a boolean in {source_label}")

    strategies = config["strategies"]
    if not isinstance(strategies, Mapping):
        raise ValueError(f"'strategies' must be a JSON object in {source_label}")

    # V4 运行目录：显式配置优先，默认仓根 configs/、output/、archive/。
    resolved_dirs: dict[str, str] = {}
    for key, default_name in (
        ("configs_dir", "configs"),
        ("output_dir", "output"),
        ("archive_dir", "archive"),
    ):
        raw = config.get(key)
        if raw is None:
            resolved = resolved_base / default_name
        else:
            if not isinstance(raw, str) or not raw.strip():
                raise ValueError(f"'{key}' must be a non-empty string in {source_label}")
            resolved = resolve_config_path(resolved_base, raw.strip())
        resolved_dirs[key] = str(resolved)

    normalized = dict(config)
    normalized["benchmark"] = benchmark.strip()
    normalized["market_data_source"] = market_data_source
    normalized["upstream_paths"] = resolved_upstream
    normalized.update(resolved_dirs)
    return normalized


def load_sim_config(
    config_path: str | Path = DEFAULT_SIM_CONFIG_PATH,
) -> dict[str, Any]:
    """Load and validate sim_config.json with runtime directory resolution."""
    path = Path(config_path).resolve()
    raw = _read_json_object(path, "sim_config")
    return _validate_sim_config(raw, str(path), base_root=_infer_repo_root(path))


def load_symbol_config(
    configs_dir: str | Path,
    ticker: str,
    defaults: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate one per-symbol config; missing fields fall back to shared defaults.

    只读校验：自动创建（缺配置用默认值）与 null 起算日回写由 run_daily_sim 负责。
    """
    path = Path(configs_dir) / f"{ticker}.json"
    if not path.is_file():
        return {
            "ticker": ticker,
            "start_date": None,
            "initial_capital": float(defaults["initial_capital"]),
            "commission_rate": float(defaults["commission_rate"]),
            "min_commission": float(defaults["min_commission"]),
            "stamp_duty_rate": float(defaults["stamp_duty_rate"]),
            "lot_size": int(defaults["lot_size"]),
            "dividend_reinvest": bool(defaults["dividend_reinvest"]),
        }
    payload = _read_json_object(path, f"symbol config {path}")
    if payload.get("ticker") != ticker:
        raise ValueError(f"Symbol config ticker mismatch in {path}: {payload.get('ticker')!r}")
    resolved = {
        "ticker": ticker,
        "start_date": payload.get("start_date"),
        "initial_capital": payload.get("initial_capital", defaults["initial_capital"]),
        "commission_rate": payload.get("commission_rate", defaults["commission_rate"]),
        "min_commission": payload.get("min_commission", defaults["min_commission"]),
        "stamp_duty_rate": payload.get("stamp_duty_rate", defaults["stamp_duty_rate"]),
        "lot_size": payload.get("lot_size", defaults["lot_size"]),
        "dividend_reinvest": payload.get("dividend_reinvest", defaults["dividend_reinvest"]),
    }
    if resolved["start_date"] is not None:
        resolved["start_date"] = _normalize_iso_date(resolved["start_date"], f"{path}.start_date")
    for key in ("initial_capital", "commission_rate", "min_commission"):
        _parse_positive_float(resolved[key], f"{path}.{key}")
    stamp_duty = resolved["stamp_duty_rate"]
    if (
        isinstance(stamp_duty, bool)
        or not isinstance(stamp_duty, (int, float))
        or not math.isfinite(float(stamp_duty))
        or float(stamp_duty) < 0.0
    ):
        raise ValueError(f"{path}.stamp_duty_rate must be finite and >= 0")
    resolved["stamp_duty_rate"] = float(stamp_duty)
    if type(resolved["lot_size"]) is not int or resolved["lot_size"] <= 0:
        raise ValueError(f"{path}.lot_size must be a positive integer")
    if not isinstance(resolved["dividend_reinvest"], bool):
        raise ValueError(f"{path}.dividend_reinvest must be a boolean")
    return resolved


def find_latest_tdx_csv(tdx_daily_dir: str | Path, symbol: str) -> Path:
    """Locate the latest YYYYMMDD_HHMMSS.csv batch file under {tdx_daily_dir}/{symbol}/."""
    symbol_dir = Path(tdx_daily_dir) / symbol
    if not symbol_dir.is_dir():
        raise FileNotFoundError(
            f"TDX daily directory not found for {symbol}: {symbol_dir}"
        )

    matched_files = sorted(
        (
            entry
            for entry in symbol_dir.iterdir()
            if entry.is_file() and TDX_BATCH_CSV_PATTERN.match(entry.name)
        ),
        key=lambda p: p.name,
    )
    if not matched_files:
        raise FileNotFoundError(
            f"No YYYYMMDD_HHMMSS.csv files found for {symbol} under {symbol_dir}"
        )
    return matched_files[-1]


def _normalize_daily_ohlcv(
    df: pd.DataFrame,
    symbol: str,
    source_label: str,
) -> pd.DataFrame:
    """Shared numeric validation + sort/dedupe for daily OHLCV frames (TDX & DuckDB).

    Input must already carry exactly the unified columns
    date/open/high/low/close/amount/volume; dates are re-parsed, all numerics are
    coerced, prices must be finite and > 0, amount/volume finite and >= 0.
    """
    raw_dates = df["date"].fillna("").astype(str).str.strip()
    parsed_dates = pd.to_datetime(raw_dates, format="mixed", errors="coerce")
    if parsed_dates.isna().any():
        bad_count = int(parsed_dates.isna().sum())
        raise ValueError(
            f"{symbol} {source_label} contains {bad_count} invalid date value(s)"
        )
    df = df.copy()
    df["date"] = parsed_dates.dt.strftime("%Y-%m-%d").astype(str)

    for col in TDX_NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)

    for col in TDX_PRICE_COLUMNS:
        values = df[col].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            bad_count = int((~np.isfinite(values)).sum())
            raise ValueError(
                f"{symbol} {source_label} contains {bad_count} NaN/non-finite value(s) in '{col}'"
            )
        if (values <= 0.0).any():
            bad_count = int((values <= 0.0).sum())
            raise ValueError(
                f"{symbol} {source_label} contains {bad_count} non-positive (<= 0) value(s) in '{col}'"
            )

    for col in ("amount", "volume"):
        values = df[col].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            bad_count = int((~np.isfinite(values)).sum())
            raise ValueError(
                f"{symbol} {source_label} contains {bad_count} NaN/non-finite value(s) in '{col}'"
            )
        if (values < 0.0).any():
            bad_count = int((values < 0.0).sum())
            raise ValueError(
                f"{symbol} {source_label} contains {bad_count} negative value(s) in '{col}'"
            )

    return (
        df.sort_values("date", kind="mergesort")
        .drop_duplicates(subset=["date"], keep="last")
        .reset_index(drop=True)
    )


def load_duckdb_daily(db_path: str | Path, symbol: str) -> pd.DataFrame:
    """Load one symbol's daily bars from QuantDataDB core.etf_daily (read-only).

    映射：date=trade_date、amount=amount_yuan、volume=vol_lot * 100.0（手 -> 股）。
    库文件缺失抛 FileNotFoundError，缺表/标的缺失/空结果/非法数值一律抛 ValueError，
    绝不回退读取 TDX。
    """
    from qri.db.reader import query
    import duckdb

    path = Path(db_path)
    source_label = f"duckdb:{path}#core.etf_daily"
    sql = (
        "SELECT trade_date, open, high, low, close, vol_lot, amount_yuan "
        "FROM core.etf_daily WHERE ts_code = ?"
    )
    try:
        raw_df = query(sql, params=[symbol], db_path=str(path))
    except duckdb.Error as exc:
        raise ValueError(f"Failed to read {source_label} for {symbol}: {exc}") from exc

    required_db_columns = {
        "trade_date", "open", "high", "low", "close", "vol_lot", "amount_yuan",
    }
    missing_cols = sorted(required_db_columns - set(raw_df.columns))
    if missing_cols:
        raise ValueError(
            f"{symbol} {source_label} missing required columns {missing_cols}"
        )
    if raw_df.empty:
        raise ValueError(f"{symbol} {source_label} has no data rows (symbol missing?)")

    df = pd.DataFrame(
        {
            "date": raw_df["trade_date"],
            "open": raw_df["open"],
            "high": raw_df["high"],
            "low": raw_df["low"],
            "close": raw_df["close"],
            "amount": raw_df["amount_yuan"],
            "volume": pd.to_numeric(raw_df["vol_lot"], errors="coerce").astype(float)
            * 100.0,
        }
    )
    df = _normalize_daily_ohlcv(df, symbol, source_label)
    df.attrs["symbol"] = symbol
    df.attrs["source_table"] = source_label
    return df


def load_tdx_daily(tdx_daily_dir: str | Path, symbol: str) -> pd.DataFrame:
    """Load, clean, sort, deduplicate, and validate the latest TDX daily CSV for a symbol."""
    csv_path = find_latest_tdx_csv(tdx_daily_dir, symbol)
    raw_df = pd.read_csv(csv_path, dtype={"date": str})

    missing_cols = [col for col in TDX_REQUIRED_COLUMNS if col not in raw_df.columns]
    if missing_cols:
        raise ValueError(
            f"{symbol} TDX CSV missing required columns {missing_cols}: {csv_path}"
        )
    if raw_df.empty:
        raise ValueError(f"{symbol} TDX CSV has no data rows: {csv_path}")

    df = raw_df.loc[:, list(TDX_REQUIRED_COLUMNS)].copy()
    df = _normalize_daily_ohlcv(df, symbol, f"TDX CSV {csv_path}")
    df.attrs["symbol"] = symbol
    df.attrs["source_csv"] = str(csv_path)
    return df


def _parse_split_events(raw_events: Any, symbol: str) -> list[dict[str, Any]]:
    if raw_events is None:
        return []
    if not isinstance(raw_events, list):
        raise ValueError(f"{symbol} split_events must be a list, got {type(raw_events).__name__}")

    parsed: list[dict[str, Any]] = []
    for idx, raw in enumerate(raw_events):
        if not isinstance(raw, Mapping):
            raise ValueError(f"{symbol} split_events[{idx}] must be an object")
        effective_date = _normalize_iso_date(
            raw.get("effective_date"), f"{symbol} split_events[{idx}].effective_date"
        )
        factor = _parse_positive_float(
            raw.get("factor"), f"{symbol} split_events[{idx}].factor"
        )
        parsed.append(
            {
                "effective_date": effective_date,
                "factor": factor,
                "ratio_desc": str(raw.get("ratio_desc") or ""),
                "source": str(raw.get("source") or ""),
                "note": str(raw.get("note") or ""),
            }
        )
    parsed.sort(key=lambda ev: ev["effective_date"])
    return parsed


def load_watchlist(watchlist_file: str | Path) -> dict[str, Any]:
    """Load watchlist.json; status is the sole on/off switch for tracking.

    返回 {"benchmark": str, "symbols": {symbol: 信息}, "active": [symbol]}。
    status/trade_ticker 等运行期字段直接来自 watchlist，不落入标的配置文件。
    """
    path = Path(watchlist_file)
    payload = _read_json_object(path, "watchlist_file")
    universe = payload.get("universe")
    if not isinstance(universe, list) or not universe:
        raise ValueError(f"watchlist 'universe' must be a non-empty list: {path}")

    benchmark = str(payload.get("benchmark") or "").strip()
    symbols: dict[str, dict[str, Any]] = {}
    for idx, item in enumerate(universe):
        if not isinstance(item, Mapping):
            raise ValueError(f"watchlist universe[{idx}] must be a JSON object: {path}")
        raw_symbol = item.get("symbol")
        if not isinstance(raw_symbol, str) or not raw_symbol.strip():
            raise ValueError(f"watchlist universe[{idx}] missing valid 'symbol': {path}")
        symbol = raw_symbol.strip()
        if symbol in symbols:
            raise ValueError(f"Duplicate symbol '{symbol}' in watchlist: {path}")
        status = str(item.get("status") or "").strip()
        if status not in WATCHLIST_STATUSES:
            raise ValueError(
                f"{symbol} has unsupported status {item.get('status')!r}; "
                f"allowed={sorted(WATCHLIST_STATUSES)} in {path}"
            )
        role = str(item.get("role") or "").strip()
        if not benchmark and role == "benchmark":
            benchmark = symbol
        symbols[symbol] = {
            "symbol": symbol,
            "name": str(item.get("name") or ""),
            "role": role,
            "status": status,
            "trade_ticker": str(item.get("trade_ticker") or "") or None,
            "note": str((item.get("manual_valuation") or {}).get("note") or "")
            if isinstance(item.get("manual_valuation"), Mapping)
            else "",
        }
    if not benchmark or benchmark not in symbols:
        raise ValueError(f"watchlist benchmark not found in universe: {path}")
    active = sorted(
        symbol for symbol, info in symbols.items()
        if info["status"] == "active" and info["role"] != "benchmark"
    )
    return {"benchmark": benchmark, "symbols": symbols, "active": active}


def _normalized_regime(raw_value: Any, label: str) -> str:
    if not isinstance(raw_value, str) or raw_value.strip() not in ROUTABLE_REGIMES:
        raise ValueError(
            f"{label} must be one of {sorted(ROUTABLE_REGIMES)}, got {raw_value!r}"
        )
    value = raw_value.strip()
    return "TRANSITION" if value == "UNRATED" else value


@dataclass(frozen=True)
class RegimeHistory:
    """sector_radar schema 3.0.0 single routing ledger with effective-date lookup."""

    schema_version: str
    records_by_symbol: dict[str, list[dict[str, str]]]
    source_path: Path | None = None

    def regime_for(self, symbol: str, trade_date: str) -> str:
        """Latest state effective on ``trade_date``; symbols without records default to TRANSITION."""
        resolved_date = _normalize_iso_date(trade_date, "trade_date")
        result = "TRANSITION"
        for record in self.records_by_symbol.get(symbol, []):
            if record["date"] > resolved_date:
                break
            result = record["state"]
        return result

    def state_start_date(self, symbol: str, trade_date: str) -> str | None:
        """First effective date of the state running on ``trade_date`` (None if default TRANSITION)."""
        resolved_date = _normalize_iso_date(trade_date, "trade_date")
        state: str | None = None
        start: str | None = None
        for record in self.records_by_symbol.get(symbol, []):
            if record["date"] > resolved_date:
                break
            if record["state"] != state:
                state = record["state"]
                start = record["date"]
        if state is None:
            return None
        return start


def load_regime_history(regime_history_file: str | Path) -> RegimeHistory:
    """Load the 3.0.0 single routing ledger (records_by_symbol {date,state,reason})."""
    path = Path(regime_history_file)
    payload = _read_json_object(path, "regime_history_file")
    schema_version = payload.get("schema_version")
    if schema_version != REGIME_HISTORY_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported regime-history schema_version {schema_version!r} in {path}; "
            f"expected {REGIME_HISTORY_SCHEMA_VERSION!r}"
        )
    raw_records = payload.get("records_by_symbol")
    if not isinstance(raw_records, Mapping):
        raise ValueError(f"Missing or invalid 'records_by_symbol' object in {path}")

    records_by_symbol: dict[str, list[dict[str, str]]] = {}
    for symbol, raw_list in raw_records.items():
        if not isinstance(symbol, str) or not symbol.strip():
            raise ValueError(f"Invalid symbol key in regime_history: {symbol!r}")
        if not isinstance(raw_list, list):
            raise ValueError(f"{symbol} records must be a list in {path}")
        parsed: list[dict[str, str]] = []
        previous_date: str | None = None
        for idx, raw_record in enumerate(raw_list):
            label = f"regime_history[{symbol}][{idx}]"
            if not isinstance(raw_record, Mapping):
                raise ValueError(f"{label} must be an object in {path}")
            record_date = _normalize_iso_date(raw_record.get("date"), f"{label}.date")
            state = _normalized_regime(raw_record.get("state"), f"{label}.state")
            if previous_date is not None and record_date <= previous_date:
                raise ValueError(
                    f"{label} dates must be strictly ascending: {record_date}"
                )
            previous_date = record_date
            parsed.append(
                {
                    "date": record_date,
                    "state": state,
                    "reason": str(raw_record.get("reason") or ""),
                }
            )
        records_by_symbol[symbol.strip()] = parsed
    return RegimeHistory(
        schema_version=schema_version,
        records_by_symbol=records_by_symbol,
        source_path=path.resolve(),
    )


def regime_streak_days(
    history: RegimeHistory,
    symbol: str,
    trade_date: str,
    trading_dates: Sequence[str],
) -> int:
    """Count calendar trading days since the current state first took effect (inclusive)."""
    state = history.regime_for(symbol, trade_date)
    start = history.state_start_date(symbol, trade_date)
    if start is None:
        return 0
    return sum(1 for day in trading_dates if start <= day <= trade_date)


@dataclass(frozen=True)
class CorporateActionsLedger:
    """Normalized and validated QuantData corporate-actions ledger.

    coverage_by_symbol 为 6t02 引入的逐标的权益覆盖截止日；旧台账无该字段时为
    空字典，消费方退回全局 as_of 兼容口径。
    """

    schema_version: str
    as_of: str | None
    coverage_by_symbol: dict[str, str]
    cash_dividends_by_symbol: dict[str, list[dict[str, Any]]]
    splits_by_symbol: dict[str, list[dict[str, Any]]]
    unverified_events: list[dict[str, Any]]


def load_corporate_actions_ledger(
    ledger_file: str | Path,
) -> CorporateActionsLedger:
    """Load and validate the versioned QuantData corporate-actions ledger."""
    path = Path(ledger_file)
    payload = _read_json_object(path, "corporate_actions_ledger_file")
    schema_version = payload.get("schema_version")
    if schema_version != CORPORATE_ACTIONS_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported corporate-actions schema_version {schema_version!r} "
            f"in {path}; expected {CORPORATE_ACTIONS_SCHEMA_VERSION!r}"
        )
    as_of = _normalize_iso_date(payload.get("as_of"), "corporate_actions.as_of")

    raw_coverage = payload.get("coverage_by_symbol")
    coverage_by_symbol: dict[str, str] = {}
    if raw_coverage is not None:
        if not isinstance(raw_coverage, Mapping):
            raise ValueError(
                f"Invalid 'coverage_by_symbol' object in {path}; expected symbol->YYYY-MM-DD"
            )
        for raw_symbol, raw_date in raw_coverage.items():
            if not isinstance(raw_symbol, str) or not raw_symbol.strip():
                raise ValueError(f"Invalid symbol key in coverage_by_symbol: {raw_symbol!r}")
            coverage_by_symbol[raw_symbol.strip()] = _normalize_iso_date(
                raw_date, f"coverage_by_symbol[{raw_symbol}]"
            )

    dividends_raw = payload.get("cash_dividends_by_symbol")
    splits_raw = payload.get("splits_by_symbol")
    if not isinstance(dividends_raw, Mapping):
        raise ValueError(
            f"Missing or invalid 'cash_dividends_by_symbol' object in {path}"
        )
    if not isinstance(splits_raw, Mapping):
        raise ValueError(f"Missing or invalid 'splits_by_symbol' object in {path}")

    unverified_events: list[dict[str, Any]] = []

    def parse_symbol_map(
        raw_map: Mapping[str, Any], *, event_kind: str
    ) -> dict[str, list[dict[str, Any]]]:
        parsed_map: dict[str, list[dict[str, Any]]] = {}
        date_key = "ex_date" if event_kind == "dividend" else "effective_date"
        value_key = "cash_per_unit" if event_kind == "dividend" else "factor"
        map_name = (
            "cash_dividends_by_symbol" if event_kind == "dividend" else "splits_by_symbol"
        )

        for raw_symbol, raw_events in raw_map.items():
            if not isinstance(raw_symbol, str) or not raw_symbol.strip():
                raise ValueError(f"Invalid symbol key in {map_name}: {raw_symbol!r}")
            symbol = raw_symbol.strip()
            if not isinstance(raw_events, list):
                raise ValueError(f"{symbol} entry in {map_name} must be a list: {path}")

            parsed_events: list[dict[str, Any]] = []
            for idx, raw_event in enumerate(raw_events):
                if not isinstance(raw_event, Mapping):
                    raise ValueError(
                        f"{symbol} {event_kind}[{idx}] must be an object in {path}"
                    )
                event_date = _normalize_iso_date(
                    raw_event.get(date_key),
                    f"{symbol} {event_kind}[{idx}].{date_key}",
                )
                value = _parse_positive_float(
                    raw_event.get(value_key),
                    f"{symbol} {event_kind}[{idx}].{value_key}",
                )
                status = raw_event.get("event_status")
                if not isinstance(status, str) or status not in {"VERIFIED", "PROVISIONAL"}:
                    raise ValueError(
                        f"{symbol} {event_kind}[{idx}].event_status must be VERIFIED or PROVISIONAL"
                    )
                source_class = raw_event.get("source_class")
                if not isinstance(source_class, str) or not source_class.strip():
                    raise ValueError(
                        f"{symbol} {event_kind}[{idx}].source_class must be non-empty"
                    )
                source_pdf = raw_event.get("source_pdf")
                source_hash = raw_event.get("source_pdf_sha256")
                if status == "VERIFIED":
                    if not isinstance(source_pdf, str) or not source_pdf.strip():
                        raise ValueError(
                            f"{symbol} {event_kind}[{idx}] VERIFIED event lacks source_pdf"
                        )
                    if not isinstance(source_hash, str) or not SHA256_PATTERN.fullmatch(source_hash):
                        raise ValueError(
                            f"{symbol} {event_kind}[{idx}] VERIFIED event has invalid source_pdf_sha256"
                        )
                event = {
                    **dict(raw_event),
                    "symbol": symbol,
                    "kind": "cash_dividend" if event_kind == "dividend" else "split",
                    date_key: event_date,
                    value_key: value,
                    "event_status": status,
                    "source_class": source_class.strip(),
                    "source_pdf": source_pdf,
                    "source_pdf_sha256": source_hash,
                }
                if status == "VERIFIED":
                    parsed_events.append(event)
                else:
                    unverified_events.append(
                        {
                            **event,
                            "date": event_date,
                            "evidence_gap": (
                                "缺少官方 PDF / SHA-256"
                                if not source_pdf or not source_hash
                                else "事件尚未达到 VERIFIED 状态"
                            ),
                        }
                    )

            parsed_events.sort(key=lambda event: event[date_key])
            parsed_map[symbol] = parsed_events
        return parsed_map

    return CorporateActionsLedger(
        schema_version=schema_version,
        as_of=as_of,
        coverage_by_symbol=coverage_by_symbol,
        cash_dividends_by_symbol=parse_symbol_map(dividends_raw, event_kind="dividend"),
        splits_by_symbol=parse_symbol_map(splits_raw, event_kind="split"),
        unverified_events=sorted(
            unverified_events, key=lambda event: (event["date"], event["symbol"], event["kind"])
        ),
    )


DUCKDB_EQUITY_SOURCE_LABEL = "duckdb:core.etf_adj+core.etf_div"
DUCKDB_ADJ_JUMP_REL_TOL = 1e-6


def _duckdb_core_tables(db_path: Path) -> set[str]:
    """Return the table names present in the local QuantDataDB ``core`` schema."""
    from qri.db.reader import query

    frame = query(
        "SELECT table_name FROM information_schema.tables WHERE table_schema = 'core'",
        db_path=str(db_path),
    )
    return {str(name) for name in frame["table_name"].tolist()}


def load_duckdb_corporate_actions(
    db_path: str | Path,
    symbols: Sequence[str],
) -> CorporateActionsLedger:
    """Extract corporate actions from QuantDataDB ``core.etf_adj`` / ``core.etf_div``.

    duckdb 模式口径（精准版方案 B，与 sector_radar 完全一致）：
    - 现金分红 = ``core.etf_div``（ex_date 非空且 div_cash_yuan_per_unit > 0，按 ts_code+ex_date 聚合）；
    - 拆分/合并 = ``core.etf_adj`` 相邻交易日 |curr_adj/prev_adj - 1| > 1e-6，且该 trade_date 不在
      同标的 ex_date 集合中；factor = prev_adj / curr_adj（与 build_forward_adjusted_daily 的
      ``split_multipliers[:idx] *= factor`` 口径一致）；
    - coverage_by_symbol = 各标的 ``core.etf_adj`` 最大 trade_date；无记录则不写入该键，
      由 ``resolve_coverage_as_of`` 返回 None 交给门禁拦截（不以全局日期冒充覆盖）。

    全程只读，且不访问 corporate_actions_ledger_file（不依赖人工审核 PDF 台账）。
    """
    from qri.db.reader import query

    import duckdb

    path = Path(db_path)
    if not path.is_file():
        raise FileNotFoundError(f"DuckDB database not found: {path}")

    try:
        core_tables = _duckdb_core_tables(path)
    except duckdb.Error as exc:
        raise ValueError(f"Failed to read core schema tables from {path}: {exc}") from exc
    has_adj = "etf_adj" in core_tables
    has_div = "etf_div" in core_tables

    coverage_by_symbol: dict[str, str] = {}
    dividends: dict[str, list[dict[str, Any]]] = {}
    splits: dict[str, list[dict[str, Any]]] = {}

    for sym in dict.fromkeys(str(s) for s in symbols):
        div_by_ex: dict[str, float] = {}
        if has_div:
            try:
                div_df = query(
                    "SELECT ex_date, SUM(div_cash_yuan_per_unit) AS cash_per_unit "
                    "FROM core.etf_div WHERE ts_code = ? AND ex_date IS NOT NULL "
                    "AND div_cash_yuan_per_unit IS NOT NULL AND div_cash_yuan_per_unit > 0 "
                    "AND div_proc = '实施' "
                    "GROUP BY ex_date ORDER BY ex_date",
                    params=[sym],
                    db_path=str(path),
                )
            except duckdb.Error as exc:
                raise ValueError(
                    f"Failed to read {DUCKDB_EQUITY_SOURCE_LABEL} dividends for {sym}: {exc}"
                ) from exc
            for raw_ex, raw_cash in zip(div_df["ex_date"], div_df["cash_per_unit"]):
                ex_date = _normalize_iso_date(raw_ex, f"{sym} core.etf_div.ex_date")
                cash = _parse_positive_float(
                    raw_cash, f"{sym} core.etf_div[{ex_date}].div_cash_yuan_per_unit"
                )
                div_by_ex[ex_date] = div_by_ex.get(ex_date, 0.0) + cash

        dividends[sym] = [
            {
                "event_no": idx,
                "symbol": sym,
                "kind": "cash_dividend",
                "ex_date": ex_date,
                "cash_per_unit": cash,
                "event_status": "VERIFIED",
                "source_class": "QuantDataDB.core.etf_div",
                "source_pdf": None,
                "source_pdf_sha256": None,
            }
            for idx, (ex_date, cash) in enumerate(sorted(div_by_ex.items()), 1)
        ]

        adj_series: list[tuple[str, float]] = []
        if has_adj:
            try:
                adj_df = query(
                    "SELECT trade_date, adj_factor FROM core.etf_adj "
                    "WHERE ts_code = ? ORDER BY trade_date",
                    params=[sym],
                    db_path=str(path),
                )
            except duckdb.Error as exc:
                raise ValueError(
                    f"Failed to read {DUCKDB_EQUITY_SOURCE_LABEL} adj factors for {sym}: {exc}"
                ) from exc
            for raw_date, raw_adj in zip(adj_df["trade_date"], adj_df["adj_factor"]):
                trade_date = _normalize_iso_date(raw_date, f"{sym} core.etf_adj.trade_date")
                adj_series.append(
                    (
                        trade_date,
                        _parse_positive_float(
                            raw_adj, f"{sym} core.etf_adj[{trade_date}].adj_factor"
                        ),
                    )
                )

        split_events: list[dict[str, Any]] = []
        previous: tuple[str, float] | None = None
        for trade_date, adj in adj_series:
            if previous is not None and abs(adj / previous[1] - 1.0) > DUCKDB_ADJ_JUMP_REL_TOL:
                if trade_date not in div_by_ex:
                    factor = previous[1] / adj
                    split_events.append(
                        {
                            "event_no": len(split_events) + 1,
                            "symbol": sym,
                            "kind": "split",
                            "effective_date": trade_date,
                            "factor": factor,
                            "ratio_desc": (
                                f"core.etf_adj {previous[1]:.6g} -> {adj:.6g}"
                                f"（factor=prev/curr={factor:.6g}）"
                            ),
                            "event_status": "VERIFIED",
                            "source_class": "QuantDataDB.core.etf_adj",
                            "source_pdf": None,
                            "source_pdf_sha256": None,
                        }
                    )
            previous = (trade_date, adj)
        splits[sym] = split_events

        if adj_series:
            coverage_by_symbol[sym] = adj_series[-1][0]

    covered = sorted(coverage_by_symbol.values())
    return CorporateActionsLedger(
        schema_version=DUCKDB_EQUITY_SOURCE_LABEL,
        as_of=covered[0] if covered else None,
        coverage_by_symbol=coverage_by_symbol,
        cash_dividends_by_symbol=dividends,
        splits_by_symbol=splits,
        unverified_events=[],
    )


def resolve_coverage_as_of(
    ledger: CorporateActionsLedger, symbols: Sequence[str],
) -> str | None:
    """按所需标的解析权益覆盖截止日（问题1 口径）。

    - 台账无逐标的覆盖字段（旧台账）：沿用全局 as_of 兼容口径；
    - 有逐标的字段但所需标的缺失：返回 None，不以全局日期冒充覆盖；
    - 否则取所需标的（本标的与基准）中较早的真实覆盖截止日。
    """
    if not ledger.coverage_by_symbol:
        return ledger.as_of
    if any(sym not in ledger.coverage_by_symbol for sym in symbols):
        return None
    return min(ledger.coverage_by_symbol[sym] for sym in symbols)


def assess_corporate_actions_gate(
    as_of: str | None,
    target_date: str,
    unverified_events: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Shared hard gate for ledger coverage and effective unverified events.

    as_of 为 None 表示台账已有逐标的覆盖字段但缺少所需标的，不以全局日期冒充覆盖。
    """
    reasons: list[str] = []
    resolved_target = _normalize_iso_date(target_date, "corporate_actions.target_date")
    if as_of is None:
        reasons.append(
            "台账逐标的权益覆盖缺失（coverage_by_symbol 无所需标的），不以全局覆盖日期冒充"
        )
    else:
        resolved_as_of = _normalize_iso_date(as_of, "corporate_actions.as_of")
        if resolved_target > resolved_as_of:
            reasons.append(
                f"公司行为台账覆盖截止 {resolved_as_of} 早于目标交易日 {resolved_target}"
            )
    active_unverified: list[dict[str, Any]] = []
    for raw_event in unverified_events or []:
        effective_date = _normalize_iso_date(
            raw_event.get("date"), "corporate_actions.unverified_event.date"
        )
        if effective_date <= resolved_target:
            active_unverified.append(dict(raw_event))
    if active_unverified:
        reasons.append(f"{len(active_unverified)} 个未 VERIFIED 公司行为已在目标日生效")
        for event in active_unverified:
            reasons.append(
                f"{event.get('event_status')} {event.get('kind')} {event.get('symbol')} "
                f"effective={event.get('date')}: {event.get('evidence_gap') or '证据状态待核验'}"
            )
    return {
        "allowed": not reasons,
        "target_date": resolved_target,
        "as_of": as_of,
        "reasons": reasons,
        "unverified_events": active_unverified,
    }


def _read_trade_calendar(
    trade_calendar_dir: str | Path,
    start_date: str | None = None,
    end_date: str | None = None,
) -> tuple[list[str], Path, list[str]]:
    """Read the newest valid BS-01 CSV covering the requested full date range."""
    directory = Path(trade_calendar_dir)
    if not directory.is_dir():
        raise FileNotFoundError(f"trade_calendar_dir not found: {directory}")
    candidates = sorted(
        (
            path
            for path in directory.iterdir()
            if path.is_file() and TRADE_CALENDAR_CSV_PATTERN.match(path.name)
        ),
        key=lambda path: path.name,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError(
            f"No YYYYMMDD_HHMMSS.csv BS-01 calendar files found under {directory}"
        )

    resolved_start = (
        _normalize_iso_date(start_date, "calendar.start_date")
        if start_date is not None
        else None
    )
    resolved_end = (
        _normalize_iso_date(end_date, "calendar.end_date")
        if end_date is not None
        else None
    )
    failures: list[str] = []
    for path in candidates:
        try:
            frame = pd.read_csv(
                path, dtype={"calendar_date": str, "is_trading_day": str}
            )
        except (OSError, pd.errors.ParserError, UnicodeDecodeError) as exc:
            failures.append(f"{path.name}: {exc}")
            continue
        required = {"calendar_date", "is_trading_day"}
        if not required.issubset(frame.columns):
            failures.append(
                f"{path.name}: missing columns {sorted(required - set(frame.columns))}"
            )
            continue
        if frame.empty:
            failures.append(f"{path.name}: no calendar rows")
            continue

        raw_dates = frame["calendar_date"].fillna("").astype(str).str.strip()
        parsed_dates = pd.to_datetime(raw_dates, format="%Y-%m-%d", errors="coerce")
        if parsed_dates.isna().any():
            failures.append(f"{path.name}: invalid calendar_date values")
            continue
        dates = parsed_dates.dt.strftime("%Y-%m-%d").tolist()
        if len(dates) != len(set(dates)):
            failures.append(f"{path.name}: duplicate calendar_date values")
            continue
        if dates != sorted(dates):
            failures.append(f"{path.name}: calendar_date values are not sorted")
            continue
        expected_days = pd.date_range(dates[0], dates[-1], freq="D").strftime(
            "%Y-%m-%d"
        ).tolist()
        if dates != expected_days:
            failures.append(f"{path.name}: calendar has missing calendar_date rows")
            continue

        flags = frame["is_trading_day"].fillna("").astype(str).str.strip()
        if not flags.isin({"0", "1"}).all():
            failures.append(f"{path.name}: is_trading_day must contain only 0/1")
            continue
        trading_dates = [dt for dt, flag in zip(dates, flags) if flag == "1"]
        if not trading_dates:
            failures.append(f"{path.name}: no is_trading_day == 1 rows")
            continue
        if resolved_start is not None and dates[0] > resolved_start:
            failures.append(
                f"{path.name}: begins at {dates[0]}, after required {resolved_start}"
            )
            continue
        if resolved_end is not None and dates[-1] < resolved_end:
            failures.append(
                f"{path.name}: ends at {dates[-1]}, before required {resolved_end}"
            )
            continue
        if resolved_start is not None and resolved_end is not None:
            if not any(resolved_start <= dt <= resolved_end for dt in trading_dates):
                failures.append(
                    f"{path.name}: no trading days in required interval "
                    f"{resolved_start}..{resolved_end}"
                )
                continue
        return trading_dates, path, dates

    detail = "; ".join(failures)
    raise ValueError(
        f"No valid BS-01 calendar covers the requested interval in {directory}. "
        f"Checked {len(candidates)} file(s): {detail}"
    )


def load_trade_calendar(
    trade_calendar_dir: str | Path,
    start_date: str | None = None,
    end_date: str | None = None,
) -> list[str]:
    """Load authoritative BS-01 dates with ``is_trading_day == 1``."""
    trading_dates, _, _ = _read_trade_calendar(
        trade_calendar_dir, start_date=start_date, end_date=end_date
    )
    if start_date is not None:
        resolved_start = _normalize_iso_date(start_date, "calendar.start_date")
        trading_dates = [dt for dt in trading_dates if dt >= resolved_start]
    if end_date is not None:
        resolved_end = _normalize_iso_date(end_date, "calendar.end_date")
        trading_dates = [dt for dt in trading_dates if dt <= resolved_end]
    return trading_dates


def _read_duckdb_trade_calendar(
    db_path: str | Path,
    start_date: str | None = None,
    end_date: str | None = None,
) -> tuple[list[str], str, list[str]]:
    """Read the SSE calendar from QuantDataDB core.trade_cal (read-only).

    返回 (trading_dates, source_label, all_calendar_dates)。校验：非空、无重复日期、
    日历日期连续无断档、is_open 仅 0/1 且存在交易日；请求区间必须被日历覆盖且区间
    内存在交易日。库文件缺失抛 FileNotFoundError，缺表/空表/非法数据抛 ValueError。
    """
    from qri.db.reader import query
    import duckdb

    path = Path(db_path)
    source_label = f"duckdb:{path}#core.trade_cal"
    sql = (
        "SELECT cal_date, is_open FROM core.trade_cal "
        "WHERE exchange = 'SSE' ORDER BY cal_date"
    )
    try:
        frame = query(sql, db_path=str(path))
    except duckdb.Error as exc:
        raise ValueError(f"Failed to read {source_label}: {exc}") from exc

    if frame.empty:
        raise ValueError(f"{source_label} has no exchange='SSE' rows")

    required = {"cal_date", "is_open"}
    missing_cols = sorted(required - set(frame.columns))
    if missing_cols:
        raise ValueError(f"{source_label} missing required columns {missing_cols}")

    raw_dates = frame["cal_date"].fillna("").astype(str).str.strip()
    parsed_dates = pd.to_datetime(raw_dates, format="%Y-%m-%d", errors="coerce")
    if parsed_dates.isna().any():
        raise ValueError(f"{source_label} contains invalid cal_date values")
    dates = parsed_dates.dt.strftime("%Y-%m-%d").tolist()
    if len(dates) != len(set(dates)):
        raise ValueError(f"{source_label} contains duplicate cal_date values")
    if dates != sorted(dates):
        raise ValueError(f"{source_label} cal_date values are not sorted")
    expected_days = pd.date_range(dates[0], dates[-1], freq="D").strftime(
        "%Y-%m-%d"
    ).tolist()
    if dates != expected_days:
        raise ValueError(f"{source_label} calendar has gaps (missing cal_date rows)")

    is_open = frame["is_open"]
    if not is_open.dropna().isin([0, 1]).all() or is_open.isna().any():
        raise ValueError(f"{source_label} is_open must contain only 0/1")
    flags = is_open.astype(int).tolist()
    trading_dates = [dt for dt, flag in zip(dates, flags) if flag == 1]
    if not trading_dates:
        raise ValueError(f"{source_label} has no is_open == 1 trading days")

    resolved_start = (
        _normalize_iso_date(start_date, "calendar.start_date")
        if start_date is not None
        else None
    )
    resolved_end = (
        _normalize_iso_date(end_date, "calendar.end_date")
        if end_date is not None
        else None
    )
    if resolved_start is not None and dates[0] > resolved_start:
        raise ValueError(
            f"{source_label} begins at {dates[0]}, after required {resolved_start}"
        )
    if resolved_end is not None and dates[-1] < resolved_end:
        raise ValueError(
            f"{source_label} ends at {dates[-1]}, before required {resolved_end}"
        )
    if resolved_start is not None and resolved_end is not None:
        if not any(resolved_start <= dt <= resolved_end for dt in trading_dates):
            raise ValueError(
                f"{source_label}: no trading days in required interval "
                f"{resolved_start}..{resolved_end}"
            )
    return trading_dates, source_label, dates


def load_trade_calendar_from_config(
    config: Mapping[str, Any],
    start_date: str | None = None,
    end_date: str | None = None,
) -> list[str]:
    """Dispatch the calendar read on config["market_data_source"]: DuckDB or BS-01.

    已校验配置（load_sim_config / _validate_sim_config 产物）下按模式读取；
    缺省无 market_data_source 时按 "tdx" 处理，绝不静默回退到另一数据源。
    """
    source = config.get("market_data_source", "tdx")
    if source == "duckdb":
        db_path = config["upstream_paths"]["quantdatadb_path"]
        trading_dates, _, _ = _read_duckdb_trade_calendar(
            db_path, start_date=start_date, end_date=end_date
        )
    elif source == "tdx":
        trading_dates = load_trade_calendar(
            config["upstream_paths"]["trade_calendar_dir"],
            start_date=start_date,
            end_date=end_date,
        )
    else:
        raise ValueError(f"Unsupported market_data_source: {source!r}")

    if start_date is not None:
        resolved_start = _normalize_iso_date(start_date, "calendar.start_date")
        trading_dates = [dt for dt in trading_dates if dt >= resolved_start]
    if end_date is not None:
        resolved_end = _normalize_iso_date(end_date, "calendar.end_date")
        trading_dates = [dt for dt in trading_dates if dt <= resolved_end]
    return trading_dates


def build_forward_adjusted_daily(
    raw_df: pd.DataFrame,
    split_events: Sequence[Mapping[str, Any]] | None = None,
    dividend_events: Mapping[str, float] | None = None,
    cutoff_date: str | None = None,
) -> pd.DataFrame:
    """Compute forward-adjusted OHLC bars matching sector_radar's split + dividend formula.

    The raw input DataFrame is never mutated. Prices on and after the last active
    corporate action carry adj_factor == 1.0 so latest comparable prices match spot prices.
    """
    if raw_df.empty:
        raise ValueError("Cannot build forward-adjusted bars from an empty DataFrame")

    dates = raw_df["date"].astype(str).tolist()
    n = len(dates)
    resolved_cutoff = (
        _normalize_iso_date(cutoff_date, "cutoff_date")
        if cutoff_date is not None
        else dates[-1]
    )

    split_multipliers = np.ones(n, dtype=float)
    if split_events:
        active_splits = [
            ev
            for ev in split_events
            if _normalize_iso_date(ev["effective_date"], "split.effective_date")
            <= resolved_cutoff
        ]
        for ev in active_splits:
            eff_date = _normalize_iso_date(ev["effective_date"], "split.effective_date")
            factor = _parse_positive_float(ev["factor"], "split.factor")
            idx = bisect_left(dates, eff_date)
            if idx > 0:
                split_multipliers[:idx] *= factor

    div_multipliers = np.ones(n, dtype=float)
    if dividend_events:
        raw_closes = raw_df["close"].to_numpy(dtype=float)
        step_factors = np.ones(n, dtype=float)
        has_active_div = False
        for raw_ex_date, raw_cash in sorted(dividend_events.items()):
            ex_date = _normalize_iso_date(raw_ex_date, "dividend.ex_date")
            if ex_date > resolved_cutoff:
                continue
            cash = _parse_positive_float(raw_cash, f"dividend[{ex_date}].cash_per_unit")
            idx = bisect_left(dates, ex_date)
            if idx <= 0:
                continue
            prev_close = float(raw_closes[idx - 1])
            if prev_close <= 0.0 or cash >= prev_close:
                raise ValueError(
                    f"Dividend on {ex_date} ({cash}) cannot be applied against prev_close={prev_close}"
                )
            step_factors[idx - 1] *= (prev_close - cash) / prev_close
            has_active_div = True

        if has_active_div:
            running = 1.0
            for i in range(n - 1, -1, -1):
                running *= float(step_factors[i])
                div_multipliers[i] = running

    adj_factors = split_multipliers * div_multipliers
    adj_df = raw_df.copy()
    for col in TDX_PRICE_COLUMNS:
        adj_df[col] = adj_df[col].to_numpy(dtype=float) * adj_factors
    adj_df["adj_factor"] = adj_factors
    return adj_df


@dataclass(frozen=True)
class MarketBundle:
    """Read-only market data for one tracked symbol plus the benchmark."""

    config: dict[str, Any]
    benchmark: str
    symbol: str
    symbols: list[str]
    bars: dict[str, pd.DataFrame]
    adjusted_bars: dict[str, pd.DataFrame]
    dividends: dict[str, dict[str, float]]
    splits: dict[str, list[dict[str, Any]]]
    regime_history: RegimeHistory
    authoritative_trading_dates: list[str]
    metadata: dict[str, Any]


def load_market_bundle(
    config: Mapping[str, Any] | str | Path,
    symbol: str,
) -> MarketBundle:
    """Load configured data for one tracked symbol and the benchmark, aligned to BS-01."""
    resolved_config = (
        load_sim_config(config)
        if isinstance(config, (str, Path))
        else _validate_sim_config(config, "config")
    )

    benchmark = resolved_config["benchmark"]
    if symbol == benchmark:
        raise ValueError(f"Tracked symbol {symbol} must differ from the benchmark")
    symbols = [benchmark, symbol]

    upstream = resolved_config["upstream_paths"]
    market_data_source = resolved_config.get("market_data_source", "tdx")
    if market_data_source == "duckdb":
        db_path = Path(upstream["quantdatadb_path"])
        daily_source_files = {
            sym: f"duckdb:{db_path}#core.etf_daily" for sym in symbols
        }
    elif market_data_source == "tdx":
        db_path = None
        daily_source_files = {}
        tdx_daily_dir = Path(upstream["tdx_daily_dir"])
    else:
        raise ValueError(f"Unsupported market_data_source: {market_data_source!r}")
    ledger_file = Path(upstream["corporate_actions_ledger_file"]) if upstream.get(
        "corporate_actions_ledger_file"
    ) else None
    regime_history_file = Path(upstream["regime_history_file"])

    # 权益事件源分派：duckdb -> QuantDataDB core.etf_adj + core.etf_div（不读 PDF 台账）；
    # tdx（冷备）-> corporate_actions_ledger.json 原有口径。
    if market_data_source == "duckdb":
        ledger = load_duckdb_corporate_actions(db_path, symbols)
        corporate_actions_source = DUCKDB_EQUITY_SOURCE_LABEL
    else:
        if ledger_file is None:
            raise ValueError(
                "upstream_paths.corporate_actions_ledger_file is required in tdx mode"
            )
        ledger = load_corporate_actions_ledger(ledger_file)
        corporate_actions_source = f"ledger:{ledger_file.name}"
    missing = [sym for sym in symbols if sym not in ledger.cash_dividends_by_symbol]
    if missing:
        raise ValueError(
            f"Corporate-actions ledger does not cover {symbols}: missing dividends={missing}"
        )

    dividends: dict[str, dict[str, float]] = {}
    splits: dict[str, list[dict[str, Any]]] = {}
    for sym in symbols:
        cash_by_date: dict[str, float] = {}
        for event in ledger.cash_dividends_by_symbol[sym]:
            ex_date = event["ex_date"]
            cash_by_date[ex_date] = cash_by_date.get(ex_date, 0.0) + float(
                event["cash_per_unit"]
            )
        dividends[sym] = dict(sorted(cash_by_date.items()))
        splits[sym] = [dict(event) for event in ledger.splits_by_symbol[sym]]

    if market_data_source == "duckdb":
        bars = {sym: load_duckdb_daily(db_path, sym) for sym in symbols}
    else:
        bars = {sym: load_tdx_daily(tdx_daily_dir, sym) for sym in symbols}
    end_dates = {sym: str(df["date"].iloc[-1]) for sym, df in bars.items()}
    latest_end_date = max(end_dates.values())
    data_end_date = min(end_dates.values())

    regime_history = load_regime_history(regime_history_file)

    if market_data_source == "duckdb":
        all_calendar_dates, calendar_file, all_calendar_rows = (
            _read_duckdb_trade_calendar(db_path)
        )
        trading_calendar = [dt for dt in all_calendar_dates if dt <= latest_end_date]
        if not trading_calendar:
            raise ValueError("No duckdb trading dates are covered by the loaded market data")
    else:
        all_calendar_dates, calendar_file, all_calendar_rows = _read_trade_calendar(
            Path(upstream["trade_calendar_dir"])
        )
        trading_calendar = [dt for dt in all_calendar_dates if dt <= latest_end_date]
        if not trading_calendar:
            raise ValueError("No BS-01 trading dates are covered by the loaded market data")

    adjusted_bars: dict[str, pd.DataFrame] = {
        sym: build_forward_adjusted_daily(
            bars[sym],
            split_events=splits[sym],
            dividend_events=dividends[sym],
            cutoff_date=data_end_date,
        )
        for sym in symbols
    }

    metadata: dict[str, Any] = {
        "latest_end_date": latest_end_date,
        "data_end_date": data_end_date,
        "end_dates": end_dates,
        "calendar_file": str(calendar_file),
        "calendar_start_date": all_calendar_rows[0],
        "calendar_end_date": all_calendar_rows[-1],
        # 问题1：门禁覆盖取本标的与基准较早的真实逐标的覆盖截止日；台账无逐标的
        # 字段时退回全局 as_of；有所需标的缺失时为 None（不以全局日期冒充覆盖）。
        "corporate_actions_as_of": resolve_coverage_as_of(ledger, symbols),
        "corporate_actions_source": corporate_actions_source,
        "corporate_actions_ledger_as_of": ledger.as_of,
        "corporate_actions_coverage_by_symbol": dict(ledger.coverage_by_symbol),
        # 只保留本标的与基准的未确认权益事件，其他标的（含 archived）不阻断。
        "unverified_corporate_action_events": [
            dict(event) for event in ledger.unverified_events if event.get("symbol") in symbols
        ],
        "regime_history_file": str(regime_history_file),
        "source_files": {
            sym: daily_source_files.get(
                sym, str(bars[sym].attrs.get("source_csv", ""))
            )
            for sym in symbols
        },
    }

    return MarketBundle(
        config=resolved_config,
        benchmark=benchmark,
        symbol=symbol,
        symbols=symbols,
        bars=bars,
        adjusted_bars=adjusted_bars,
        dividends=dividends,
        splits=splits,
        regime_history=regime_history,
        authoritative_trading_dates=trading_calendar,
        metadata=metadata,
    )
