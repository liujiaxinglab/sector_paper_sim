"""Minimal daily runner for sector_paper_sim V4.

The summary CSV is the sealed-date frontier. Each new trading day is preflighted
for every active symbol before any ledger is written. The runner then advances
one day at a time and never rewrites a sealed date.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_loader import (
    DEFAULT_SIM_CONFIG_PATH,
    ISO_DATE_PATTERN,
    REPO_ROOT,
    assess_corporate_actions_gate,
    load_market_bundle,
    load_sim_config,
    load_symbol_config,
    load_trade_calendar_from_config,
    load_watchlist,
    resolve_config_path,
)
from src.engine import ACCOUNT_IDS, ENGINE_SCHEMA_VERSION, SimulationEngine
from src.portfolio_summary import SUMMARY_DAILY_COLUMNS, build_and_save_summary
from src.reporter import (
    NAV_CSV_COLUMNS,
    TRADES_CSV_COLUMNS,
    build_daily_report,
    export_nav_daily_csv,
    export_trades_csv,
    load_state_json,
    nav_rows,
    read_csv_rows,
    render_csv,
    save_daily_snapshot,
    save_json_file,
    save_latest_report,
    save_state_json,
)

CHINA_TZ = timezone(timedelta(hours=8))
SYMBOL_CONFIG_ORDER = (
    "ticker", "start_date", "initial_capital", "commission_rate",
    "min_commission", "stamp_duty_rate", "lot_size", "dividend_reinvest",
)


def _beijing_now() -> datetime:
    return datetime.now(tz=CHINA_TZ)


def resolve_target_date(
    as_of: str | None, trading_dates: Sequence[str], now: datetime,
) -> str:
    """Resolve the latest BS-01 trading date not later than the requested date."""
    today = now.date().isoformat()
    cutoff = as_of or today
    try:
        parsed = date.fromisoformat(cutoff)
        if parsed.isoformat() != cutoff:
            raise ValueError
    except ValueError as exc:
        raise ValueError(f"日期必须为 YYYY-MM-DD，实际为 {cutoff!r}") from exc
    candidates = [day for day in trading_dates if day <= cutoff]
    if not candidates:
        raise ValueError(f"BS-01 日历中没有 {cutoff} 及之前的交易日")
    return candidates[-1]


def _strict_iso_date(raw_value: Any) -> str | None:
    """Return the strict YYYY-MM-DD date text, or None when the value is invalid."""
    if not isinstance(raw_value, str):
        return None
    text = raw_value.strip()
    if not ISO_DATE_PATTERN.fullmatch(text):
        return None
    try:
        parsed = date.fromisoformat(text)
    except ValueError:
        return None
    return parsed.isoformat() if parsed.isoformat() == text else None


def _resolve_min_start_date(config: Mapping[str, Any]) -> str | None:
    """Resolve the earliest allowed start date; None means no gate.

    - missing / None / "" -> no gate (formal sim_config.json behavior unchanged);
    - "regime_history" -> earliest valid record date under records_by_symbol of
      upstream_paths.regime_history_file (missing file / no valid date -> None);
    - any other string -> strict YYYY-MM-DD, invalid values raise ValueError.
    """
    raw_value = config.get("min_start_date")
    if raw_value is None or raw_value == "":
        return None
    if not isinstance(raw_value, str):
        raise ValueError(
            f"min_start_date 必须为 'regime_history' 或 YYYY-MM-DD，实际为 {raw_value!r}"
        )
    if raw_value == "regime_history":
        upstream = config.get("upstream_paths")
        raw_path = upstream.get("regime_history_file") if isinstance(upstream, Mapping) else None
        if not isinstance(raw_path, str) or not raw_path.strip():
            return None
        regime_path = resolve_config_path(REPO_ROOT, raw_path.strip())
        if not regime_path.is_file():
            return None
        try:
            payload = json.loads(regime_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(payload, Mapping):
            return None
        records_by_symbol = payload.get("records_by_symbol")
        if not isinstance(records_by_symbol, Mapping):
            return None
        dates: list[str] = []
        for records in records_by_symbol.values():
            if not isinstance(records, list):
                continue
            for record in records:
                if not isinstance(record, Mapping):
                    continue
                resolved = _strict_iso_date(record.get("date"))
                if resolved is not None:
                    dates.append(resolved)
        return min(dates) if dates else None
    resolved = _strict_iso_date(raw_value)
    if resolved is None:
        raise ValueError(
            f"min_start_date 必须为 'regime_history' 或 YYYY-MM-DD，实际为 {raw_value!r}"
        )
    return resolved


def _read_sealed_date(output_dir: Path) -> str | None:
    """Read the last sealed date from summary_daily.csv."""
    rows = read_csv_rows(output_dir / "summary_daily.csv", SUMMARY_DAILY_COLUMNS)
    if not rows:
        return None
    sealed = rows[-1].get("date", "")
    try:
        if date.fromisoformat(sealed).isoformat() != sealed:
            raise ValueError
    except ValueError as exc:
        raise ValueError(f"summary_daily.csv 最后一行日期非法: {sealed!r}") from exc
    return sealed


def archive_round(output_dir: Path, archive_dir: Path, ticker: str) -> Path | None:
    """Move a symbol's whole current round to a unique flat archive directory."""
    source = output_dir / ticker
    if not source.is_dir() or not any(source.iterdir()):
        return None

    state_path = source / "state.json"
    if state_path.is_file():
        state = load_state_json(state_path)
        start = str(state.get("start_date") or "unknown")
        end = str(state.get("last_processed_date") or start)
    else:
        start = end = "unknown"

    rounds_dir = archive_dir / "rounds"
    rounds_dir.mkdir(parents=True, exist_ok=True)
    base = f"{ticker}_{start}_{end}"
    destination = rounds_dir / base
    sequence = 2
    while destination.exists():
        destination = rounds_dir / f"{base}_{sequence}"
        sequence += 1
    shutil.move(str(source), str(destination))
    return destination


def _reset_symbol_start_date(configs_dir: Path, ticker: str) -> None:
    path = configs_dir / f"{ticker}.json"
    if not path.is_file():
        return
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["start_date"] = None
    save_json_file(payload, path)


def _write_symbol_config(
    configs_dir: Path, ticker: str, config: Mapping[str, Any], start_date: str,
) -> None:
    payload = {key: config[key] for key in SYMBOL_CONFIG_ORDER}
    payload["start_date"] = start_date
    save_json_file(payload, configs_dir / f"{ticker}.json")


def _preflight_all_days(
    config: Mapping[str, Any],
    active: Sequence[str],
    days: Sequence[str],
) -> dict[str, Any]:
    """Load all active bundles and validate every day before writing any runtime file."""
    bundles: dict[str, Any] = {}
    failures: list[str] = []
    for ticker in active:
        bundle = load_market_bundle(config, ticker)
        bundles[ticker] = bundle
        symbol_frame = bundle.bars[ticker]
        benchmark_frame = bundle.bars[bundle.benchmark]
        for symbol_name, frame in ((ticker, symbol_frame), (bundle.benchmark, benchmark_frame)):
            invalid_ohlc = (
                (frame["low"] > frame[["open", "close"]].min(axis=1))
                | (frame["high"] < frame[["open", "close"]].max(axis=1))
                | (frame["high"] < frame["low"])
            )
            if bool(invalid_ohlc.any()):
                bad_date = str(frame.loc[invalid_ohlc, "date"].iloc[0])
                failures.append(f"{symbol_name}: OHLC 区间非法 {bad_date}")
        symbol_dates = set(symbol_frame["date"].astype(str))
        benchmark_dates = set(benchmark_frame["date"].astype(str))
        for day in days:
            if day not in symbol_dates:
                failures.append(f"{ticker}: 缺少 {day} 日线")
            if day not in benchmark_dates:
                failures.append(f"{bundle.benchmark}: {ticker} 所需基准缺少 {day} 日线")
            gate = assess_corporate_actions_gate(
                bundle.metadata.get("corporate_actions_as_of"),
                day,
                bundle.metadata.get("unverified_corporate_action_events", []),
            )
            if not gate["allowed"]:
                failures.extend(f"{ticker}: {reason}" for reason in gate["reasons"])
    if failures:
        detail = "\n".join(f"- {item}" for item in failures)
        raise ValueError("跑前全检未通过；本次运行没有写入任何账本：\n" + detail)
    return bundles


def _committed_rows(
    symbol_dir: Path, state: Mapping[str, Any],
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Read the prior round's CSV rows and verify its checkpoint frontier."""
    through = state.get("last_processed_date")
    if through is None:
        return [], []
    nav = [
        row for row in read_csv_rows(symbol_dir / "nav_daily.csv", NAV_CSV_COLUMNS)
        if row["date"] <= through
    ]
    trades = [
        row for row in read_csv_rows(symbol_dir / "trades.csv", TRADES_CSV_COLUMNS)
        if row["date"] <= through
    ]
    frontier = {row["account"]: row for row in nav if row["date"] == through}
    if set(frontier) != set(ACCOUNT_IDS):
        raise ValueError(f"{symbol_dir}: nav_daily.csv 未完整覆盖检查点 {through}")
    for account, row in frontier.items():
        saved = state["accounts"][account]
        for key in ("cash", "equity", "nav", "peak_equity", "max_drawdown"):
            if abs(float(row[key]) - float(saved[key])) > 1e-8:
                raise ValueError(
                    f"{symbol_dir}: {through} 的 nav_daily.csv 与 state.json 不一致 ({account}.{key})"
                )
    return nav, trades


def _write_round_outputs(
    symbol_dir: Path,
    engine: SimulationEngine,
    previous_nav: list[dict[str, str]],
    previous_trades: list[dict[str, str]],
    *,
    symbol_name: str,
) -> None:
    """Publish one day's reports and ledgers, then save its state snapshot."""
    for day in engine.daily_results:
        report = build_daily_report(
            day,
            symbol=engine.symbol,
            symbol_name=symbol_name,
            start_date=engine.start_date,
            trading_days=engine.trading_days_processed,
        )
        save_daily_snapshot(symbol_dir, day["date"], report)
        save_latest_report(symbol_dir, report)

    export_trades_csv(
        (trade for day in engine.daily_results for trade in day["trades"]),
        symbol_dir / "trades.csv",
        previous_rows=previous_trades,
    )
    export_nav_daily_csv(
        (row for day in engine.daily_results for row in nav_rows(day)),
        symbol_dir / "nav_daily.csv",
        previous_rows=previous_nav,
    )
    state_payload = engine.export_state()
    for day in engine.daily_results:
        snapshot_path = symbol_dir / "states" / f"{day['date']}.json"
        snapshot_path.parent.mkdir(parents=True, exist_ok=True)
        if snapshot_path.exists():
            if load_state_json(snapshot_path) != state_payload:
                raise ValueError(f"状态快照已存在且内容不同，拒绝覆盖: {snapshot_path}")
        else:
            save_state_json(state_payload, snapshot_path)
    save_state_json(state_payload, symbol_dir / "state.json")


def _current_round_changes(
    output_dir: Path,
    active: Sequence[str],
    symbol_configs: Mapping[str, Mapping[str, Any]],
    sealed_date: str | None,
) -> tuple[list[str], list[str]]:
    """Return (inactive directories, active rounds requiring a fresh start)."""
    active_set = set(active)
    inactive = [
        path.name for path in output_dir.iterdir()
        if path.is_dir() and path.name not in active_set
    ] if output_dir.is_dir() else []
    reset: list[str] = []
    for ticker in active:
        symbol_dir = output_dir / ticker
        state_path = symbol_dir / "state.json"
        if not state_path.is_file():
            if symbol_dir.is_dir() and any(symbol_dir.iterdir()):
                raise ValueError(f"{ticker} 存在运行目录但缺少 state.json；请人工核对，不自动覆盖")
            continue
        state = load_state_json(state_path)
        last = state.get("last_processed_date")
        if sealed_date is not None and not last:
            raise ValueError(
                f"{ticker} 的 state.json 没有 last_processed_date，但组合总账已封存到 {sealed_date}"
            )
        if sealed_date is not None and last and last > sealed_date:
            raise ValueError(
                f"{ticker} 的标的账本已推进到 {last}，但组合总账只封存到 {sealed_date}；"
                "请先核对账本，不自动覆盖"
            )
        if sealed_date is not None and last and last < sealed_date:
            raise ValueError(
                f"{ticker} 的标的账本只到 {last}，但组合总账已封存到 {sealed_date}；"
                "请使用 --force-rebuild 核对后重算，不自动另起一轮"
            )
        configured_capital = float(symbol_configs[ticker]["initial_capital"])
        saved_capital = float(state["initial_capital"])
        if abs(configured_capital - saved_capital) > 1e-9:
            reset.append(ticker)
    return inactive, reset


def _prepare_round_changes(
    config: Mapping[str, Any],
    inactive: Sequence[str],
    reset: Sequence[str],
) -> None:
    output_dir = Path(config["output_dir"])
    archive_dir = Path(config["archive_dir"])
    configs_dir = Path(config["configs_dir"])
    for ticker in inactive:
        destination = archive_round(output_dir, archive_dir, ticker)
        _reset_symbol_start_date(configs_dir, ticker)
        if destination:
            print(f"[退场归档] {ticker} -> {destination}")
    for ticker in reset:
        destination = archive_round(output_dir, archive_dir, ticker)
        _reset_symbol_start_date(configs_dir, ticker)
        if destination:
            print(f"[新轮归档] {ticker} -> {destination}")


def run_daily_sim(
    *,
    config_path: str | Path = DEFAULT_SIM_CONFIG_PATH,
    as_of: str | None = None,
    dry_run: bool = False,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Preflight, then advance every missing trading day in chronological order."""
    now = now or _beijing_now()
    config = load_sim_config(config_path)
    watchlist = load_watchlist(config["upstream_paths"]["watchlist_file"])
    trading_dates = load_trade_calendar_from_config(config)
    target = resolve_target_date(as_of, trading_dates, now)

    min_start = _resolve_min_start_date(config)
    if min_start is not None and target < min_start:
        print(f"[早于起跑日跳过] 目标 {target} < 最早允许起跑日 {min_start}，绝不提前建账")
        return {
            "target": target, "active": list(watchlist["active"]),
            "results": [], "summary": None, "incomplete": [],
            "skipped": True, "dry_run": dry_run,
        }

    output_dir = Path(config["output_dir"])
    configs_dir = Path(config["configs_dir"])
    archive_dir = Path(config["archive_dir"])
    sealed_date = _read_sealed_date(output_dir)

    if sealed_date is not None and target <= sealed_date:
        print(f"该日期已封存，跳过：目标 {target}，已封存至 {sealed_date}")
        return {
            "target": target, "active": list(watchlist["active"]),
            "results": [], "summary": None, "incomplete": [],
            "skipped": True, "dry_run": dry_run,
        }

    if sealed_date is None:
        existing_states = [
            path for path in output_dir.glob("*/state.json")
        ] if output_dir.is_dir() else []
        if existing_states:
            raise ValueError(
                "发现标的 state.json，但 summary_daily.csv 没有封存日期；"
                "为避免重复记账，请先核对或恢复组合总账"
            )
        symbol_configs = {
            ticker: load_symbol_config(configs_dir, ticker, config["account_defaults"])
            for ticker in watchlist["active"]
        }
        configured_starts = [
            str(item["start_date"]) for item in symbol_configs.values()
            if item.get("start_date")
        ]
        first_date = min(configured_starts) if configured_starts else target
        if first_date not in trading_dates:
            raise ValueError(f"首轮起算日 {first_date} 不在 BS-01 交易日历中")
    else:
        symbol_configs = {
            ticker: load_symbol_config(configs_dir, ticker, config["account_defaults"])
            for ticker in watchlist["active"]
        }
        first_date = sealed_date

    if sealed_date is None:
        days = [day for day in trading_dates if day >= first_date and day <= target]
    else:
        days = [day for day in trading_dates if sealed_date < day <= target]
    if not days:
        print(f"没有需要推进的交易日：目标 {target}")
        return {
            "target": target, "active": list(watchlist["active"]),
            "results": [], "summary": None, "incomplete": [],
            "skipped": True, "dry_run": dry_run,
        }

    bundles = _preflight_all_days(config, watchlist["active"], days)
    print(
        f"[跑前全检通过] {len(watchlist['active'])} 只 active，"
        f"{len(days)} 个交易日：{days[0]} 至 {days[-1]}"
    )
    if dry_run:
        print("[DRY-RUN] 数据全检通过；未修改 configs/output/archive")
        return {
            "target": target, "active": list(watchlist["active"]),
            "results": [], "summary": None, "incomplete": [],
            "skipped": False, "dry_run": True,
        }

    configs_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    archive_dir.mkdir(parents=True, exist_ok=True)
    inactive, reset = _current_round_changes(
        output_dir, watchlist["active"], symbol_configs, sealed_date,
    )
    _prepare_round_changes(config, inactive, reset)
    reset_set = set(reset)

    all_results: list[dict[str, Any]] = []
    summary_result: dict[str, Any] | None = None
    for day_index, trade_date in enumerate(days):
        pending: list[tuple[str, SimulationEngine, list[dict[str, str]], list[dict[str, str]], str]] = []
        for ticker in watchlist["active"]:
            symbol_dir = output_dir / ticker
            state_path = symbol_dir / "state.json"
            state = None
            if state_path.is_file() and not (day_index == 0 and ticker in reset_set):
                state = load_state_json(state_path)
                if state.get("schema_version") != ENGINE_SCHEMA_VERSION:
                    raise ValueError(
                        f"{ticker}: state schema {state.get('schema_version')!r} "
                        f"与当前引擎 {ENGINE_SCHEMA_VERSION} 不一致"
                    )
                last = state.get("last_processed_date")
                if last and last >= trade_date:
                    raise ValueError(
                        f"{ticker}: 时间线只进不退，检查点 {last} 不早于待处理日 {trade_date}"
                    )
                symbol_config = {
                    **symbol_configs[ticker],
                    "start_date": str(state["start_date"]),
                }
                previous_nav, previous_trades = _committed_rows(symbol_dir, state)
                round_start = str(state["start_date"])
            else:
                round_start = trade_date
                symbol_config = {**symbol_configs[ticker], "start_date": round_start}
                previous_nav, previous_trades = [], []

            engine = SimulationEngine(
                bundles[ticker], state,
                start_date=round_start,
                symbol_config=symbol_config,
            )
            engine.run(end_date=trade_date)
            if engine.last_processed_date != trade_date:
                raise ValueError(
                    f"{ticker}: 引擎未推进到 {trade_date}，实际为 {engine.last_processed_date}"
                )
            pending.append((
                ticker, engine, previous_nav, previous_trades,
                str(watchlist["symbols"].get(ticker, {}).get("name") or ""),
            ))

        # 先完成全部 active 的内存计算，再开始写入当日账本。
        if day_index == 0:
            for ticker in watchlist["active"]:
                state_path = output_dir / ticker / "state.json"
                if not state_path.is_file() or ticker in reset_set:
                    _write_symbol_config(
                        configs_dir, ticker, symbol_configs[ticker], trade_date,
                    )
        for ticker, engine, previous_nav, previous_trades, symbol_name in pending:
            _write_round_outputs(
                output_dir / ticker, engine, previous_nav, previous_trades,
                symbol_name=symbol_name,
            )
            all_results.append({
                "ticker": ticker,
                "date": trade_date,
                "status": "OK",
                "last_processed_date": engine.last_processed_date,
            })

        summary_result = build_and_save_summary(
            config, watchlist, trade_date, now=now,
        )
        print(f"[已封存] {trade_date} | active {len(watchlist['active'])}")

    return {
        "target": target,
        "active": list(watchlist["active"]),
        "results": all_results,
        "summary": summary_result,
        "incomplete": [],
        "skipped": False,
        "dry_run": False,
    }


def _truncate_csv(path: Path, columns: tuple[str, ...], from_date: str, key) -> None:
    rows = read_csv_rows(path, columns)
    kept = [row for row in rows if row["date"] < from_date]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        render_csv(columns, kept, key=key),
        encoding="utf-8",
        newline="",
    )


def _check_rebuild_boundaries(
    config: Mapping[str, Any],
    watchlist: Mapping[str, Any],
    from_date: str,
    latest_date: str,
) -> None:
    output_dir = Path(config["output_dir"])
    archive_rounds = Path(config["archive_dir"]) / "rounds"
    active = set(watchlist["active"])

    for ticker in watchlist["active"]:
        state_path = output_dir / ticker / "state.json"
        if not state_path.is_file():
            raise ValueError(f"跨归档边界，不支持自动重算，请人工处理：{ticker} 缺少当前 state.json")
        state = load_state_json(state_path)
        start = str(state.get("start_date") or "")
        last = str(state.get("last_processed_date") or "")
        if not start or from_date < start:
            raise ValueError(f"跨归档边界，不支持自动重算，请人工处理：{ticker} 本轮起点 {start}")
        if last != latest_date:
            raise ValueError(
                f"跨归档边界，不支持自动重算，请人工处理：{ticker} 检查点 {last} != 总账末日 {latest_date}"
            )
        symbol_config = load_symbol_config(
            config["configs_dir"], ticker, config["account_defaults"],
        )
        if abs(float(symbol_config["initial_capital"]) - float(state["initial_capital"])) > 1e-9:
            raise ValueError(f"跨归档边界，不支持自动重算，请人工处理：{ticker} 本金已变更")
        configured_start = symbol_config.get("start_date")
        if configured_start and str(configured_start) != start:
            raise ValueError(f"跨归档边界，不支持自动重算，请人工处理：{ticker} 配置起点与 state 不一致")

    if archive_rounds.is_dir():
        for state_path in archive_rounds.rglob("state.json"):
            state = load_state_json(state_path)
            start = str(state.get("start_date") or "")
            end = str(state.get("last_processed_date") or "")
            if start and end and start <= latest_date and end >= from_date:
                raise ValueError(
                    f"跨归档边界，不支持自动重算，请人工处理：发现归档轮 {state_path.parent.name}"
                )

    if output_dir.is_dir():
        for symbol_dir in output_dir.iterdir():
            if not symbol_dir.is_dir() or symbol_dir.name in active:
                continue
            state_path = symbol_dir / "state.json"
            if not state_path.is_file():
                continue
            state = load_state_json(state_path)
            start = str(state.get("start_date") or "")
            end = str(state.get("last_processed_date") or "")
            if start and end and start <= latest_date and end >= from_date:
                raise ValueError(
                    f"跨归档边界，不支持自动重算，请人工处理：发现未归档退场轮 {symbol_dir.name}"
                )


def _truncate_output_for_rebuild(
    output_dir: Path,
    active: Sequence[str],
    from_date: str,
    trading_dates: Sequence[str],
) -> None:
    _truncate_csv(
        output_dir / "summary_daily.csv", SUMMARY_DAILY_COLUMNS, from_date,
        key=lambda row: (row["date"], row["account"]),
    )
    for ticker in active:
        symbol_dir = output_dir / ticker
        state_path = symbol_dir / "state.json"
        if not state_path.is_file():
            raise ValueError(f"{ticker}: 重算缺少 state.json")
        state = load_state_json(state_path)
        start_date = str(state["start_date"])
        reset_round = from_date == start_date

        _truncate_csv(
            symbol_dir / "nav_daily.csv", NAV_CSV_COLUMNS, from_date,
            key=lambda row: (row["date"], row["account"]),
        )
        _truncate_csv(
            symbol_dir / "trades.csv", TRADES_CSV_COLUMNS, from_date,
            key=lambda row: (row["date"], row["account"], int(row["trade_id"])),
        )

        if from_date == start_date:
            state_path.unlink()
        else:
            previous_trade_dates = [day for day in trading_dates if day < from_date]
            if not previous_trade_dates:
                raise ValueError(f"{ticker}: {from_date} 没有前一交易日，不能恢复状态快照")
            previous_trade_date = previous_trade_dates[-1]
            previous_snapshot = symbol_dir / "states" / f"{previous_trade_date}.json"
            if not previous_snapshot.is_file():
                raise ValueError(
                    f"{ticker}: 缺少前一交易日 {previous_trade_date} 状态快照，不能安全重算"
                )
            snapshot_state = load_state_json(previous_snapshot)
            if snapshot_state.get("last_processed_date") != previous_trade_date:
                raise ValueError(f"{ticker}: 状态快照日期与内容不一致: {previous_snapshot}")
            shutil.copy2(previous_snapshot, state_path)

        snapshots_dir = symbol_dir / "states"
        if snapshots_dir.is_dir():
            for path in snapshots_dir.glob("????-??-??.json"):
                if path.stem >= from_date:
                    path.unlink()
        history_dir = symbol_dir / "history"
        if history_dir.is_dir():
            for path in history_dir.glob("nav_????????.md"):
                date_text = path.stem.removeprefix("nav_")
                if date_text.isdigit() and f"{date_text[:4]}-{date_text[4:6]}-{date_text[6:]}" >= from_date:
                    path.unlink()
        (symbol_dir / "nav_latest.md").unlink(missing_ok=True)
        if reset_round:
            shutil.rmtree(symbol_dir)

    (output_dir / "summary_latest.md").unlink(missing_ok=True)


def _rebuild_comparison(
    before_output: Path,
    after_output: Path,
    active: Sequence[str],
    from_date: str,
) -> str:
    before_summary = read_csv_rows(before_output / "summary_daily.csv", SUMMARY_DAILY_COLUMNS)
    after_summary = read_csv_rows(after_output / "summary_daily.csv", SUMMARY_DAILY_COLUMNS)
    before_map = {
        (row["date"], row["account"]): row
        for row in before_summary if row["date"] >= from_date
    }
    after_map = {
        (row["date"], row["account"]): row
        for row in after_summary if row["date"] >= from_date
    }
    lines = [
        "重算差异预览",
        "",
        "## 组合净值与盈亏差额",
        "",
        "| 日期 | 账户 | 原净值 | 新净值 | 净值差 | 原累计盈亏 | 新累计盈亏 | 盈亏差 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    summary_diff_start = len(lines)
    for key in sorted(before_map.keys() | after_map.keys()):
        old = before_map.get(key)
        new = after_map.get(key)
        if old is None or new is None:
            lines.append(f"| {key[0]} | {key[1]} | {'缺行' if old is None else old['nav']} | {'缺行' if new is None else new['nav']} | — | — | — | — |")
            continue
        old_nav, new_nav = float(old["nav"]), float(new["nav"])
        old_pnl, new_pnl = float(old["cum_pnl_amount"]), float(new["cum_pnl_amount"])
        if abs(old_nav - new_nav) > 1e-12 or abs(old_pnl - new_pnl) > 1e-8:
            lines.append(
                f"| {key[0]} | {key[1]} | {old_nav:.6f} | {new_nav:.6f} | "
                f"{new_nav-old_nav:+.6f} | {old_pnl:+,.2f} | {new_pnl:+,.2f} | {new_pnl-old_pnl:+,.2f} |"
            )

    if len(lines) == summary_diff_start:
        lines.append("| 无净值或累计盈亏变化 | — | — | — | — | — | — | — |")

    lines.extend([
        "",
        "## 各标的成交变化",
        "",
        "| 标的 | 原成交笔数 | 新成交笔数 | 新增 | 删除 | 原手续费 | 新手续费 | 手续费差 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    import math
    from collections import Counter
    for ticker in active:
        old_rows = [
            row for row in read_csv_rows(before_output / ticker / "trades.csv", TRADES_CSV_COLUMNS)
            if row["date"] >= from_date
        ]
        new_rows = [
            row for row in read_csv_rows(after_output / ticker / "trades.csv", TRADES_CSV_COLUMNS)
            if row["date"] >= from_date
        ]
        def fingerprint(row):
            return tuple(row.get(key, "") for key in (
                "date", "account", "trade_id", "symbol", "action", "side",
                "shares", "price", "commission", "stamp_duty",
            ))
        old_counter = Counter(fingerprint(row) for row in old_rows)
        new_counter = Counter(fingerprint(row) for row in new_rows)
        added = sum((new_counter - old_counter).values())
        removed = sum((old_counter - new_counter).values())
        old_fees = math.fsum(float(row["commission"]) + float(row["stamp_duty"]) for row in old_rows)
        new_fees = math.fsum(float(row["commission"]) + float(row["stamp_duty"]) for row in new_rows)
        lines.append(
            f"| {ticker} | {len(old_rows)} | {len(new_rows)} | {added} | {removed} | "
            f"{old_fees:,.2f} | {new_fees:,.2f} | {new_fees-old_fees:+,.2f} |"
        )
    return "\n".join(lines)


def force_rebuild(
    *,
    config_path: str | Path,
    from_date: str,
    reason: str,
    confirm: bool,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Preview a bounded rebuild in a temp copy; replace output only after confirmation."""
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("--force-rebuild 必须提供非空 --reason")
    now = now or _beijing_now()
    config = load_sim_config(config_path)
    watchlist = load_watchlist(config["upstream_paths"]["watchlist_file"])
    trading_dates = load_trade_calendar_from_config(config)
    if from_date not in trading_dates:
        raise ValueError(f"--from {from_date} 不是 BS-01 确认的交易日")

    output_dir = Path(config["output_dir"])
    archive_dir = Path(config["archive_dir"])
    latest_date = _read_sealed_date(output_dir)
    if latest_date is None or from_date > latest_date:
        raise ValueError(f"--from {from_date} 必须不晚于已封存末日 {latest_date}")
    _check_rebuild_boundaries(config, watchlist, from_date, latest_date)

    temp_root = Path(tempfile.mkdtemp(prefix="sector_paper_sim_rebuild_"))
    try:
        preview_output = temp_root / "output"
        shutil.copytree(output_dir, preview_output)
        preview_configs = temp_root / "configs"
        source_configs = Path(config["configs_dir"])
        if source_configs.is_dir():
            shutil.copytree(source_configs, preview_configs)
        else:
            preview_configs.mkdir(parents=True)

        preview_archive = temp_root / "archive"
        preview_archive.mkdir()
        preview_config_path = temp_root / "sim_config.json"
        preview_config = dict(config)
        preview_config["output_dir"] = str(preview_output)
        preview_config["configs_dir"] = str(preview_configs)
        preview_config["archive_dir"] = str(preview_archive)
        preview_config_path.write_text(
            json.dumps(preview_config, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

        _truncate_output_for_rebuild(preview_output, watchlist["active"], from_date, trading_dates)
        run_daily_sim(
            config_path=preview_config_path,
            as_of=latest_date,
            now=now,
        )
        comparison = _rebuild_comparison(
            output_dir, preview_output, watchlist["active"], from_date,
        )
        print(comparison)

        backup_dir: Path | None = None
        if confirm:
            backup_root = archive_dir / "manual_backups"
            backup_root.mkdir(parents=True, exist_ok=True)
            stamp = now.strftime("%Y%m%d_%H%M%S")
            backup_dir = backup_root / stamp
            suffix = 2
            while backup_dir.exists():
                backup_dir = backup_root / f"{stamp}_{suffix}"
                suffix += 1
            shutil.copytree(output_dir, backup_dir)

            staging = output_dir.with_name(output_dir.name + ".rebuild_staging")
            if staging.exists():
                shutil.rmtree(staging)
            shutil.copytree(preview_output, staging)
            old_dir = output_dir.with_name(output_dir.name + ".rebuild_old")
            old_suffix = 2
            while old_dir.exists():
                old_dir = output_dir.with_name(f"{output_dir.name}.rebuild_old_{old_suffix}")
                old_suffix += 1
            try:
                output_dir.rename(old_dir)
                staging.rename(output_dir)
                log_path = archive_dir / "override_log.txt"
                safe_reason = " ".join(reason.split())
                shutil.rmtree(old_dir)
                with log_path.open("a", encoding="utf-8", newline="\n") as stream:
                    stream.write(
                        f"{now.isoformat(timespec='seconds')} | from={from_date} | "
                        f"reason={safe_reason} | backup={backup_dir}\n"
                    )
            except Exception:
                if output_dir.exists():
                    shutil.rmtree(output_dir, ignore_errors=True)
                if backup_dir.exists():
                    shutil.copytree(backup_dir, output_dir, dirs_exist_ok=True)
                elif old_dir.exists():
                    shutil.copytree(old_dir, output_dir, dirs_exist_ok=True)
                if old_dir.exists():
                    shutil.rmtree(old_dir, ignore_errors=True)
                if staging.exists():
                    shutil.rmtree(staging, ignore_errors=True)
                raise
            print(f"[FORCE-REBUILD 已确认落盘] 备份目录：{backup_dir}")
        else:
            print("[FORCE-REBUILD 预览] 未修改正式 output；确认后才会备份并落盘")

        return {
            "from": from_date,
            "latest": latest_date,
            "confirmed": confirm,
            "backup_dir": str(backup_dir) if backup_dir else None,
            "comparison": comparison,
        }
    finally:
        shutil.rmtree(temp_root, ignore_errors=True)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="sector_paper_sim V4 日频模拟与组合总账")
    parser.add_argument("--config", type=Path, default=DEFAULT_SIM_CONFIG_PATH, help="模拟配置路径")
    parser.add_argument("--as-of", help="截止交易日 YYYY-MM-DD")
    parser.add_argument("--dry-run", action="store_true", help="只做全量数据预检，不写入文件")
    parser.add_argument("--force-rebuild", action="store_true", help="受控历史重算")
    parser.add_argument("--from", dest="from_date", help="重算起始交易日 YYYY-MM-DD")
    parser.add_argument("--reason", help="历史重算原因（必填）")
    parser.add_argument("--confirm", action="store_true", help="确认将预览结果备份后写入正式 output")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        if args.force_rebuild:
            if args.as_of or args.dry_run:
                parser.error("--force-rebuild 不能与 --as-of 或 --dry-run 同时使用")
            if not args.from_date:
                parser.error("--force-rebuild 必须提供 --from")
            if not args.reason or not args.reason.strip():
                parser.error("--force-rebuild 必须提供非空 --reason")
            force_rebuild(
                config_path=args.config,
                from_date=args.from_date,
                reason=args.reason,
                confirm=args.confirm,
            )
            return 0
        if args.from_date or args.reason or args.confirm:
            parser.error("--from/--reason/--confirm 只能与 --force-rebuild 一起使用")
        outcome = run_daily_sim(
            config_path=args.config,
            as_of=args.as_of,
            dry_run=args.dry_run,
        )
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
        print(f"[运行失败] {exc}", file=sys.stderr)
        return 2
    return 0 if not outcome["incomplete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
