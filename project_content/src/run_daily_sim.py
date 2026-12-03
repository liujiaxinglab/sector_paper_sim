"""Unified daily entry: loop active symbols, account each independently (V4).

运行底线（V4 保留）：同日不重复记账；交易日北京时间 15:30 后才正式推进当日；
目标日真实日线齐备（缺数据停止该标的记账，不以旧价格推进）；分红拆股准确
（公司行为台账门禁保留）。退出/恢复/改本金按轮归档 archive_dir/rounds/<ticker>/，
不造卖单、不倒改历史；组合资金增减不算盈亏。
"""

from __future__ import annotations

import argparse
import json
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
import shutil
import sys
from typing import Any, Mapping, Sequence

if not __package__:
    # Support invocation by absolute script path from any working directory.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_loader import (
    DEFAULT_SIM_CONFIG_PATH,
    assess_corporate_actions_gate,
    load_market_bundle,
    load_sim_config,
    load_symbol_config,
    load_trade_calendar,
    load_watchlist,
)
from src.engine import ACCOUNT_IDS, ENGINE_SCHEMA_VERSION, SimulationEngine
from src.portfolio_summary import build_and_save_summary
from src.reporter import (
    NAV_CSV_COLUMNS,
    TRADES_CSV_COLUMNS,
    build_daily_report,
    export_nav_daily_csv,
    export_trades_csv,
    load_state_json,
    nav_rows,
    read_csv_rows,
    save_daily_snapshot,
    save_json_file,
    save_latest_report,
    save_state_json,
)

CHINA_TZ = timezone(timedelta(hours=8))
FORMAL_ADVANCE_TIME = time(15, 30)

SYMBOL_CONFIG_ORDER = (
    "ticker", "start_date", "initial_capital", "commission_rate",
    "min_commission", "stamp_duty_rate", "lot_size", "dividend_reinvest",
)


def _beijing_now() -> datetime:
    return datetime.now(tz=CHINA_TZ)


def resolve_target_date(
    as_of: str | None, trading_dates: Sequence[str], now: datetime,
) -> str:
    """Pick the latest accounting date; today advances only after Beijing 15:30."""
    today = now.date().isoformat()
    if as_of is not None:
        try:
            parsed = date.fromisoformat(as_of)
            if parsed.isoformat() != as_of:
                raise ValueError
        except ValueError as exc:
            raise ValueError(f"--as-of requires a valid YYYY-MM-DD date, got {as_of!r}") from exc
        candidates = [day for day in trading_dates if day <= as_of]
        if not candidates:
            raise ValueError(f"--as-of {as_of} precedes the loaded BS-01 calendar")
    else:
        candidates = [day for day in trading_dates if day <= today]
        if not candidates:
            raise ValueError("BS-01 calendar has no trading day on or before today")
    if candidates[-1] == today and now.time() < FORMAL_ADVANCE_TIME:
        # 交易日北京时间 15:30 后才正式推进当日（--as-of 同规则；历史日期不受影响）。
        candidates = candidates[:-1]
        if not candidates:
            raise ValueError("BS-01 calendar has no completed trading day before today")
    return candidates[-1]


def _round_artifacts_exist(symbol_dir: Path) -> bool:
    return any(
        (symbol_dir / name).is_file()
        for name in ("state.json", "nav_daily.csv", "trades.csv", "nav_latest.md")
    ) or any((symbol_dir / "history").glob("nav_????????.md"))


def archive_round(output_dir: Path, archive_dir: Path, ticker: str) -> Path | None:
    """Move output_dir/<ticker>/ into archive_dir/rounds/<ticker>/<start>_<end>[_seq]/."""
    source = output_dir / ticker
    if not source.is_dir() or not _round_artifacts_exist(source):
        return None
    state_path = source / "state.json"
    if state_path.is_file():
        state = load_state_json(state_path)
        start = str(state.get("start_date") or "unknown")
        end = str(state.get("last_processed_date") or start)
    else:
        start = end = "unknown"
    rounds_dir = archive_dir / "rounds" / ticker
    rounds_dir.mkdir(parents=True, exist_ok=True)
    base = f"{start}_{end}"
    destination = rounds_dir / base
    sequence = 2
    while destination.exists():
        destination = rounds_dir / f"{base}-{sequence}"
        sequence += 1
    shutil.move(str(source), str(destination))
    return destination


def _reset_symbol_start_date(configs_dir: Path, ticker: str) -> None:
    """Exit/capital-change bookkeeping: the next activation starts a fresh round."""
    path = configs_dir / f"{ticker}.json"
    if not path.is_file():
        return
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("start_date") is None:
        return
    payload["start_date"] = None
    save_json_file(payload, path)


def ensure_symbol_config(
    configs_dir: Path, ticker: str, defaults: Mapping[str, Any], *, dry_run: bool,
) -> dict[str, Any]:
    """Load the per-symbol config, auto-creating it from shared defaults when missing."""
    path = configs_dir / f"{ticker}.json"
    config = load_symbol_config(configs_dir, ticker, defaults)
    if not path.is_file() and not dry_run:
        save_json_file(
            {key: config[key] for key in SYMBOL_CONFIG_ORDER}, path
        )
    return config


def _committed_rows(output_dir: Path, state: Mapping[str, Any]) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Read published ledger rows through the checkpoint and verify the frontier matches state."""
    through = state.get("last_processed_date")
    if through is None:
        return [], []
    stored_nav = read_csv_rows(output_dir / "nav_daily.csv", NAV_CSV_COLUMNS)
    stored_trades = read_csv_rows(output_dir / "trades.csv", TRADES_CSV_COLUMNS)
    nav = [row for row in stored_nav if row["date"] <= through]
    trades = [row for row in stored_trades if row["date"] <= through]
    if len(nav) < len(ACCOUNT_IDS):
        raise ValueError(
            f"nav_daily.csv does not cover checkpoint date {through}; "
            "归档旧轮或使用 --from-scratch 重放"
        )
    frontier = {row["account"]: row for row in nav if row["date"] == through}
    if set(frontier) != set(ACCOUNT_IDS):
        raise ValueError(
            f"nav_daily.csv is missing account rows for checkpoint date {through}"
        )
    for account_id, row in frontier.items():
        saved = state["accounts"][account_id]
        for key in ("cash", "equity", "nav", "peak_equity", "max_drawdown"):
            if float(row[key]) != saved[key]:
                raise ValueError(
                    f"nav_daily.csv frontier disagrees with state.json for {account_id} "
                    f"on {through}; 归档旧轮或使用 --from-scratch 重放"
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
    days = engine.daily_results
    first_day_number = engine.trading_days_processed - len(days) + 1
    for number, day in enumerate(days, first_day_number):
        report = build_daily_report(
            day, symbol=engine.symbol, symbol_name=symbol_name,
            start_date=engine.start_date, trading_days=number,
        )
        save_daily_snapshot(symbol_dir, day["date"], report)
        if day is days[-1]:
            save_latest_report(symbol_dir, report)
    export_trades_csv(
        (trade for day in days for trade in day["trades"]),
        symbol_dir / "trades.csv", previous_rows=previous_trades,
    )
    export_nav_daily_csv(
        (row for day in days for row in nav_rows(day)),
        symbol_dir / "nav_daily.csv", previous_rows=previous_nav,
    )
    # The checkpoint is published last.
    save_state_json(engine.export_state(), symbol_dir / "state.json")


def run_symbol_round(
    config: Mapping[str, Any],
    ticker: str,
    target: str,
    now: datetime,
    *,
    dry_run: bool,
    from_scratch: bool,
) -> dict[str, Any]:
    """Account one active symbol through ``target``; missing data stops its ledger."""
    defaults = config["account_defaults"]
    output_dir = Path(config["output_dir"])
    symbol_dir = output_dir / ticker
    state = None
    if not from_scratch and (symbol_dir / "state.json").is_file():
        state = load_state_json(symbol_dir / "state.json")

    symbol_config = ensure_symbol_config(
        Path(config["configs_dir"]), ticker, defaults, dry_run=dry_run
    )
    round_start: str | None = symbol_config.get("start_date")
    if state is not None:
        if state.get("schema_version") != ENGINE_SCHEMA_VERSION:
            raise ValueError(
                f"{ticker}: state.json schema {state.get('schema_version')!r} is not "
                f"{ENGINE_SCHEMA_VERSION}; 归档旧轮后重建"
            )
        saved_capital = float(state["initial_capital"])
        if abs(saved_capital - float(symbol_config["initial_capital"])) > 1e-9:
            # 改本金：旧轮按最后记账资产冻结归档，新轮另起，不算盈亏。
            state = None
            round_start = None
            if not dry_run:
                destination = archive_round(output_dir, Path(config["archive_dir"]), ticker)
                _reset_symbol_start_date(Path(config["configs_dir"]), ticker)
                print(f"[改本金] {ticker} 旧轮已归档至 {destination}，新轮另起")
        else:
            round_start = str(state["start_date"])
    elif round_start is None and _round_artifacts_exist(symbol_dir):
        # 无检查点的残缺轮：视为旧轮归档后另起。
        if not dry_run:
            destination = archive_round(output_dir, Path(config["archive_dir"]), ticker)
            print(f"[残缺轮] {ticker} 旧产物已归档至 {destination}")
        round_start = None

    bundle = load_market_bundle(config, ticker)
    data_end = bundle.metadata["data_end_date"]
    effective_end = min(target, data_end)

    gate = assess_corporate_actions_gate(
        bundle.metadata["corporate_actions_as_of"],
        effective_end,
        bundle.metadata.get("unverified_corporate_action_events", []),
    )
    if not gate["allowed"]:
        return {
            "ticker": ticker,
            "status": "BLOCKED",
            "reasons": gate["reasons"],
            "effective_end": effective_end,
        }

    if round_start is None:
        # 首次正式运行：取当前目标交易日作为本轮起算日并回写标的配置；
        # 若该标的数据滞后于目标日，则从首个有数据的交易日起算，补齐后可续跑。
        round_start = min(target, effective_end)
        if not dry_run:
            path = Path(config["configs_dir"]) / f"{ticker}.json"
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["start_date"] = round_start
            save_json_file(payload, path)
        symbol_config = {**symbol_config, "start_date": round_start}
    if effective_end < round_start:
        return {
            "ticker": ticker,
            "status": "NO_DATA",
            "reason": f"行情截止 {data_end} 早于本轮起算日 {round_start}",
            "effective_end": effective_end,
        }

    engine = SimulationEngine(
        bundle, None if from_scratch else state,
        start_date=round_start, symbol_config=symbol_config,
    )
    if state is not None and not from_scratch:
        last = engine.last_processed_date
        if last is not None and last >= effective_end:
            if last >= target:
                # SKIPPED 仅限真正同日已完成（检查点已达目标交易日）。
                return {
                    "ticker": ticker,
                    "status": "SKIPPED",
                    "reason": f"同日已完成（检查点 {last} >= 目标 {target}）",
                    "last_processed_date": last,
                }
            # 数据滞后：已推进到行情截止但仍未达目标日，归为未完成并如实汇报。
            return {
                "ticker": ticker,
                "status": "OK",
                "round_start": round_start,
                "last_processed_date": last,
                "processed_dates": [],
                "complete": False,
                "lag_note": (
                    f"行情/台账截止 {last}，早于目标 {target}；"
                    "缺数据已停止该标的记账，未以旧价格推进"
                ),
            }
        previous_nav, previous_trades = _committed_rows(symbol_dir, state)
    else:
        previous_nav, previous_trades = [], []

    processed = engine.run(end_date=effective_end)
    result = {
        "ticker": ticker,
        "status": "OK",
        "round_start": round_start,
        "last_processed_date": engine.last_processed_date,
        "processed_dates": processed["processed_dates"],
        "complete": engine.last_processed_date == target,
    }
    if engine.last_processed_date < target:
        result["lag_note"] = (
            f"行情/台账截止 {engine.last_processed_date}，早于目标 {target}；"
            "缺数据已停止该标的记账，未以旧价格推进"
        )
    if dry_run:
        for day in engine.daily_results:
            accounts = day["accounts"]
            print(
                f"[DRY-RUN] {ticker} {day['date']} | "
                + " ".join(f"{k} NAV {accounts[k]['nav']:.6f}" for k in ACCOUNT_IDS)
            )
        return result
    _write_round_outputs(
        symbol_dir, engine, previous_nav, previous_trades, symbol_name=_symbol_name(config, ticker)
    )
    return result


def _symbol_name(config: Mapping[str, Any], ticker: str) -> str:
    watchlist = load_watchlist(config["upstream_paths"]["watchlist_file"])
    return str(watchlist["symbols"].get(ticker, {}).get("name") or "")


def run_daily_sim(
    *,
    config_path: str | Path = DEFAULT_SIM_CONFIG_PATH,
    as_of: str | None = None,
    dry_run: bool = False,
    from_scratch: bool = False,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Loop active watchlist symbols, account each round, then publish the portfolio ledger."""
    now = now or _beijing_now()
    config = load_sim_config(config_path)
    watchlist = load_watchlist(config["upstream_paths"]["watchlist_file"])
    trading_dates = load_trade_calendar(config["upstream_paths"]["trade_calendar_dir"])
    target = resolve_target_date(as_of, trading_dates, now)

    configs_dir = Path(config["configs_dir"])
    output_dir = Path(config["output_dir"])
    archive_dir = Path(config["archive_dir"])
    if not dry_run:
        configs_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)
        (archive_dir / "rounds").mkdir(parents=True, exist_ok=True)

        # 退出 active 的标的：按最后记账资产冻结归档，不造卖单，不倒改历史。
        for existing in sorted(output_dir.iterdir()):
            if existing.is_dir() and existing.name not in watchlist["active"]:
                destination = archive_round(output_dir, archive_dir, existing.name)
                if destination is not None:
                    _reset_symbol_start_date(configs_dir, existing.name)
                    print(f"[退出] {existing.name} 旧轮已归档至 {destination}")

    results: list[dict[str, Any]] = []
    for ticker in watchlist["active"]:
        print(f"== {ticker} ==")
        try:
            results.append(
                run_symbol_round(
                    config, ticker, target, now, dry_run=dry_run, from_scratch=from_scratch
                )
            )
        except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
            # 缺数据/坏数据只停止该标的记账，不阻断其他标的，也不发布虚假完整总账。
            print(f"[运行失败] {ticker}: {exc}", file=sys.stderr)
            results.append({"ticker": ticker, "status": "FAILED", "reason": str(exc)})

    summary_result: dict[str, Any] | None = None
    if not dry_run:
        summary_result = build_and_save_summary(config, watchlist, target, now=now)

    incomplete = [
        r["ticker"] for r in results
        if (r.get("status") == "OK" and not r.get("complete"))
        or r.get("status") not in ("OK", "SKIPPED")
    ]
    prefix = "[DRY-RUN] " if dry_run else ""
    print(
        f"{prefix}目标交易日 {target} | active {len(watchlist['active'])} 只 | "
        f"OK {sum(1 for r in results if r['status'] == 'OK')} | 未完成 {incomplete or '无'}"
    )
    return {
        "target": target,
        "active": list(watchlist["active"]),
        "results": results,
        "summary": summary_result,
        "incomplete": incomplete,
        "dry_run": dry_run,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="sector_paper_sim V4 单标模拟与组合总账统一入口")
    parser.add_argument("--config", type=Path, default=DEFAULT_SIM_CONFIG_PATH, help="模拟配置路径")
    parser.add_argument("--as-of", help="截止日 YYYY-MM-DD（默认按北京时间与交易日历取最新完成交易日）")
    parser.add_argument("--from-scratch", action="store_true", help="忽略检查点，从本轮起算日重放并覆盖")
    parser.add_argument("--dry-run", action="store_true", help="只计算并输出终端摘要，不写任何文件")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        outcome = run_daily_sim(
            config_path=args.config, as_of=args.as_of,
            dry_run=args.dry_run, from_scratch=args.from_scratch,
        )
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
        print(f"[运行失败] {exc}", file=sys.stderr)
        return 2
    if any(result["status"] in ("FAILED", "BLOCKED") for result in outcome["results"]):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
