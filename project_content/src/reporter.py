"""Atomic per-symbol checkpoints, CSV ledgers and Markdown reports (V4)."""

from __future__ import annotations

import csv
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Callable, Iterable, Mapping

from src.engine import ACCOUNT_IDS

ACCOUNT_LABELS = {
    "A": "A 路由实验盘",
    "B1": "B1 纯机械海龟",
    "B2": "B2 纯机械网格",
    "C": "C 死拿 B&H",
    "D": "D 沪深300对照",
}

TRADES_CSV_COLUMNS = (
    "date", "account", "trade_id", "symbol", "action", "side", "shares", "price",
    "notional", "commission", "stamp_duty", "net_cash_flow", "regime", "trigger_price",
    "grid_level", "note",
)
NAV_CSV_COLUMNS = (
    "date", "account", "nav", "cash", "market_value", "equity", "daily_return", "cum_return",
    "peak_equity", "drawdown", "max_drawdown", "dividend_cash", "trades_today",
)


def _atomic_write_text(path: Path, content: str, *, immutable: bool = False) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if immutable and path.exists():
        if path.read_text(encoding="utf-8") != content:
            raise ValueError(
                f"Immutable output conflict at {path}; archive it or start a new round"
            )
        return path
    temporary = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=path.parent,
            prefix=f".{path.name}.", suffix=".tmp", delete=False,
        ) as stream:
            temporary = Path(stream.name)
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        if immutable:
            # Publish only if the date does not already have a snapshot.
            try:
                os.link(temporary, path)
            except FileExistsError:
                if path.read_text(encoding="utf-8") != content:
                    raise ValueError(
                        f"Immutable output conflict at {path}; archive it or start a new round"
                    )
        else:
            os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return path


def save_state_json(state: Mapping[str, Any], output_path: str | Path) -> Path:
    content = json.dumps(state, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    return _atomic_write_text(Path(output_path), content)


def load_state_json(input_path: str | Path) -> dict[str, Any]:
    path = Path(input_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return payload


def save_json_file(
    payload: Mapping[str, Any], output_path: str | Path, *, immutable: bool = False,
) -> Path:
    content = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    return _atomic_write_text(Path(output_path), content, immutable=immutable)


def load_json_file(input_path: str | Path) -> dict[str, Any]:
    path = Path(input_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return payload


def read_csv_rows(path: Path, columns: tuple[str, ...]) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if tuple(reader.fieldnames or ()) != columns:
            raise ValueError(f"Unexpected CSV header in {path}")
        rows = list(reader)
    if any(None in row or None in row.values() for row in rows):
        raise ValueError(f"Invalid CSV row width in {path}")
    return rows


def _export_csv(
    path: Path, columns: tuple[str, ...], rows: Iterable[Mapping[str, Any]],
    previous_rows: Iterable[Mapping[str, Any]], key: Callable[[Mapping[str, Any]], tuple],
) -> Path:
    return _atomic_write_text(
        path, render_csv(columns, rows, previous_rows=previous_rows, key=key)
    )


def render_csv(
    columns: tuple[str, ...], rows: Iterable[Mapping[str, Any]],
    *, previous_rows: Iterable[Mapping[str, Any]] = (),
    key: Callable[[Mapping[str, Any]], tuple],
) -> str:
    merged = {key(row): row for row in previous_rows}
    merged.update((key(row), row) for row in rows)
    buffer = StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(merged[k] for k in sorted(merged))
    return buffer.getvalue()


def export_trades_csv(
    trades: Iterable[Mapping[str, Any]], output_path: str | Path,
    *, previous_rows: Iterable[Mapping[str, Any]] = (),
) -> Path:
    return _export_csv(
        Path(output_path), TRADES_CSV_COLUMNS, trades, previous_rows,
        key=lambda trade: (trade["date"], trade["account"], int(trade["trade_id"])),
    )


def export_nav_daily_csv(
    rows: Iterable[Mapping[str, Any]], output_path: str | Path,
    *, previous_rows: Iterable[Mapping[str, Any]] = (),
) -> Path:
    return _export_csv(
        Path(output_path), NAV_CSV_COLUMNS, rows, previous_rows,
        key=lambda row: (row["date"], row["account"]),
    )


def nav_rows(day: Mapping[str, Any]) -> Iterable[dict[str, Any]]:
    for account_id, metrics in day["accounts"].items():
        yield {
            "date": day["date"], "account": account_id, **metrics,
        }


def valuation_markers(day: Mapping[str, Any]) -> Iterable[str]:
    for symbol in day["suspended"]:
        yield f"{symbol} [停牌按前收估值 {day['date']}]"
    for symbol in day["lagged"]:
        yield f"{symbol} [行情滞后按前收估值 {day['date']}]"


def build_daily_report(
    day: Mapping[str, Any], *, symbol: str, symbol_name: str, start_date: str,
    trading_days: int,
) -> str:
    lines = [
        f"# {symbol} {symbol_name} 日频净值",
        "",
        f"- 本轮起算日 {start_date}",
        f"- 净值日 {day['date']}",
        f"- 本轮累计交易日 {trading_days}",
        f"- 当日目标路由 {day.get('target_regime', '—')}",
        "",
        "| 账户 | 净值 | 日收益 | 累计收益 | 回撤 | 最大回撤 | 现金 | 持仓市值 | 权益 | 当日成交 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for account_id, metrics in day["accounts"].items():
        lines.append(
            f"| {ACCOUNT_LABELS[account_id]} | {metrics['nav']:.6f} | {metrics['daily_return']:+.2%} | "
            f"{metrics['cum_return']:+.2%} | {metrics['drawdown']:.2%} | {metrics['max_drawdown']:.2%} | "
            f"{metrics['cash']:,.2f} | {metrics['market_value']:,.2f} | {metrics['equity']:,.2f} | "
            f"{metrics['trades_today']} |"
        )
    lines.extend([
        "", "## A 账户收盘持仓与路由", "",
        "| 标的 | 名称 | 目标路由 | 已执行路由 | 待清仓 | 持仓股数 | 网格挂单 | 收盘价 |",
        "| --- | --- | --- | --- | --- | ---: | ---: | ---: |",
    ])
    routed = day.get("routed_positions") or {}
    for sym, position in routed.items():
        close = day["closes"].get(sym)
        valuation = f"{close:.4f}" if close is not None else "—"
        lines.append(
            f"| {sym} | {symbol_name} | {position['target_regime']} | "
            f"{position['active_regime'] or '—'} | {position['pending_liquidation'] or '—'} | "
            f"{position['shares']:,} | {position['grid_orders']} | {valuation} |"
        )

    if day["suspended"] or day["lagged"]:
        lines.extend(["", "## 停牌与缺失行情", ""])
        lines.extend(f"- {marker}" for marker in valuation_markers(day))
    if day["events"]:
        lines.extend(["", "## 公司行为", ""])
        for event in day["events"]:
            label = f"{event['account']} {event['symbol']} {event['event_type']}"
            if event["event_type"] == "DIVIDEND_CASH":
                lines.append(f"- {label} {event['div_cash']:,.6f} 元")
            else:
                lines.append(f"- {label} {event['old_shares']:,} 股 → {event['new_shares']:,} 股")
    if day["trades"]:
        lines.extend(["", "## 当日成交", "",
                      "| 账户 | trade_id | 动作 | 方向 | 股数 | 价格 | 金额 | 佣金 |",
                      "| --- | ---: | --- | --- | ---: | ---: | ---: | ---: |"])
        for trade in day["trades"]:
            lines.append(
                f"| {trade['account']} | {trade['trade_id']} | {trade['action']} | {trade['side']} | "
                f"{trade['shares']:,} | {trade['price']:.4f} | {trade['notional']:,.2f} | "
                f"{trade['commission']:,.2f} |"
            )
    return "\n".join(lines) + "\n"


def snapshot_path(output_dir: Path, trade_date: str) -> Path:
    return output_dir / "history" / f"nav_{trade_date.replace('-', '')}.md"


def save_daily_snapshot(output_dir: Path, trade_date: str, content: str) -> Path:
    return _atomic_write_text(snapshot_path(output_dir, trade_date), content, immutable=True)


def save_latest_report(output_dir: Path, content: str) -> Path:
    return _atomic_write_text(output_dir / "nav_latest.md", content)
