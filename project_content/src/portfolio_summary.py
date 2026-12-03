"""Portfolio-level ledger and summary across all active symbols (V4).

日收益口径（Task 6t04 步骤5）：
- 日收益 = 当日所有 active 标的投资盈亏之和 / 同一范围期初资产之和；
- 所有 active 标的无论持仓还是空仓（含 TRAP_OFF、TRANSITION）都计入当日期初分母，
  现金也属于组合资产；
- 新标的期初为投入本金；
- 退出或换本金不是亏盈（其资产直接移出分母与分子，不产生盈亏项）；
- 日收益连乘；累计金额为各日投资盈亏之和；
- 无在跟资金保持前日净值并说明，不能用当前资产除最初本金。
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Mapping

from src.data_loader import (
    load_regime_history,
    load_trade_calendar,
    regime_streak_days,
)
from src.engine import ACCOUNT_IDS
from src.reporter import (
    NAV_CSV_COLUMNS,
    TRADES_CSV_COLUMNS,
    load_state_json,
    read_csv_rows,
    render_csv,
)
from src.strategies import max_affordable_shares

STRATEGY_ACCOUNTS = ("A", "B1", "B2", "C", "D")
PERFORMANCE_ACCOUNTS = ("A", "B1", "B2", "C")
SUMMARY_DAILY_COLUMNS = (
    "date", "account", "tracked_count", "begin_assets", "pnl_amount", "daily_return",
    "nav", "cum_pnl_amount", "cum_return", "max_drawdown", "note",
)

TURTLE_EXEC_NOTE = "海龟55/20收盘确认、次日开盘执行；跳空/除权可改变实际成交"
GRID_EXEC_NOTE = "网格挂单按实际开盘撮合；跳空/除权可改变实际成交"


@dataclass
class SymbolLedger:
    ticker: str
    name: str
    trade_ticker: str | None
    state: Mapping[str, Any]
    nav_rows: list[dict[str, str]]
    trades: list[dict[str, str]]

    @property
    def initial_capital(self) -> float:
        return float(self.state["initial_capital"])

    @property
    def last_processed_date(self) -> str | None:
        return self.state.get("last_processed_date")


def load_symbol_ledgers(
    config: Mapping[str, Any], watchlist: Mapping[str, Any],
) -> list[SymbolLedger]:
    output_dir = Path(config["output_dir"])
    ledgers: list[SymbolLedger] = []
    for ticker in watchlist["active"]:
        symbol_dir = output_dir / ticker
        state_path = symbol_dir / "state.json"
        if not state_path.is_file():
            continue
        info = watchlist["symbols"].get(ticker, {})
        ledgers.append(
            SymbolLedger(
                ticker=ticker,
                name=str(info.get("name") or ""),
                trade_ticker=info.get("trade_ticker"),
                state=load_state_json(state_path),
                nav_rows=read_csv_rows(symbol_dir / "nav_daily.csv", NAV_CSV_COLUMNS),
                trades=read_csv_rows(symbol_dir / "trades.csv", TRADES_CSV_COLUMNS),
            )
        )
    return ledgers


def _account_dates(ledgers: list[SymbolLedger], account: str) -> dict[str, dict[str, dict[str, str]]]:
    """nav rows indexed [date][ticker] for one account across current-round ledgers."""
    index: dict[str, dict[str, dict[str, str]]] = {}
    for ledger in ledgers:
        for row in ledger.nav_rows:
            if row["account"] == account:
                index.setdefault(row["date"], {})[ledger.ticker] = row
    return index


def compute_portfolio_series(
    ledgers: list[SymbolLedger],
) -> dict[str, list[dict[str, Any]]]:
    """Portfolio daily ledger per account: begin assets, P&L, chained nav, max drawdown."""
    series: dict[str, list[dict[str, Any]]] = {}
    for account in ACCOUNT_IDS:
        rows_by_date = _account_dates(ledgers, account)
        all_dates = sorted(rows_by_date)
        nav = 1.0
        peak_nav = 1.0
        max_drawdown = 0.0
        cum_pnl = 0.0
        prev_equity: dict[str, float] = {}
        capital_by_symbol = {ledger.ticker: ledger.initial_capital for ledger in ledgers}
        account_rows: list[dict[str, Any]] = []
        for trade_date in all_dates:
            begin_sum = 0.0
            pnl_sum = 0.0
            tracked = 0
            day_rows = rows_by_date[trade_date]
            for ticker in sorted(day_rows):
                row = day_rows[ticker]
                equity = float(row["equity"])
                previous = prev_equity.get(ticker)
                begin = previous if previous is not None else capital_by_symbol[ticker]
                begin_sum += begin
                pnl_sum += equity - begin
                prev_equity[ticker] = equity
                tracked += 1
            # 退出（当日无行的旧在跟标的）按最后记账资产移出组合，不算盈亏：
            for ticker in list(prev_equity):
                if ticker not in day_rows:
                    del prev_equity[ticker]
            if begin_sum > 0:
                daily_return = pnl_sum / begin_sum
                nav *= 1.0 + daily_return
                cum_pnl += pnl_sum
                note = ""
            else:
                daily_return = 0.0
                note = "无在跟资金，保持前日净值"
            peak_nav = max(peak_nav, nav)
            drawdown = nav / peak_nav - 1.0
            max_drawdown = min(max_drawdown, drawdown)
            account_rows.append(
                {
                    "date": trade_date,
                    "account": account,
                    "tracked_count": tracked,
                    "begin_assets": begin_sum,
                    "pnl_amount": pnl_sum,
                    "daily_return": daily_return,
                    "nav": nav,
                    "cum_pnl_amount": cum_pnl,
                    "cum_return": nav - 1.0,
                    "max_drawdown": max_drawdown,
                    "note": note,
                }
            )
        series[account] = account_rows
    return series


def _buy_stats(ledgers: list[SymbolLedger], trade_date: str) -> dict[str, tuple[int, float]]:
    stats = {account: [0, 0.0] for account in ACCOUNT_IDS}
    for ledger in ledgers:
        for trade in ledger.trades:
            if trade["date"] == trade_date and trade["side"] == "BUY":
                bucket = stats.setdefault(trade["account"], [0, 0.0])
                bucket[0] += 1
                bucket[1] += (
                    float(trade["notional"]) + float(trade["commission"]) + float(trade["stamp_duty"])
                )
    return {account: (count, cash) for account, (count, cash) in stats.items()}


def _fmt_amount_pct(amount: float, pct: float) -> str:
    return f"{amount:+,.2f} ({pct:+.2%})"


def _drawdown_cell(amount: float, pct: float) -> str:
    return f"{amount:,.2f} ({pct:.2%})"


def _turtle_reference(
    ledger: SymbolLedger, account: str, fees: tuple[float, float, float], lot_size: int,
) -> tuple[str, str, str]:
    """Return (参考触发价, 参考股数, 说明) for a turtle-style account."""
    state = ledger.state["accounts"].get(account, {})
    symbol_states = state.get("symbol_states") or {}
    strategy = symbol_states.get(ledger.ticker) or {}
    intent = strategy.get("pending_turtle")
    position = (state.get("positions") or {}).get(ledger.ticker) or {}
    shares = int(position.get("shares") or 0)
    equity = float(state.get("equity") or 0.0)
    cash = float(state.get("cash") or 0.0)
    commission_rate, min_commission, stamp_duty_rate = fees
    if intent is not None:
        trigger = float(intent["trigger_price"])
        if intent["side"] == "BUY":
            budget = min(equity, cash)
            estimated = max_affordable_shares(
                budget, trigger, lot_size, commission_rate, min_commission, stamp_duty_rate
            )
            return (
                f"{trigger:.4f}（55日高收盘确认，明日开盘买）",
                f"{estimated:,}",
                "按预算/费用整手估算",
            )
        estimated = shares
        return (
            f"{trigger:.4f}（20日低收盘确认，明日开盘卖）",
            f"{estimated:,}",
            "按可卖量（T+1）估算",
        )
    if shares:
        return "无", "—", "持仓中，等待20日低收盘确认"
    return "无", "—", "空仓，等待55日高收盘确认"


def _grid_reference(
    ledger: SymbolLedger, fees: tuple[float, float, float], lot_size: int,
) -> tuple[str, str, str]:
    state = ledger.state["accounts"].get("B2", {})
    symbol_states = state.get("symbol_states") or {}
    strategy = symbol_states.get(ledger.ticker) or {}
    grid = strategy.get("grid")
    position = (state.get("positions") or {}).get(ledger.ticker) or {}
    held = int(position.get("shares") or 0)
    cash = float(state.get("cash") or 0.0)
    commission_rate, min_commission, stamp_duty_rate = fees
    if grid is None:
        return "无", "—", "未初始化网格，待实际开盘初始化"
    orders = grid.get("pending_orders") or []
    buy_orders = [o for o in orders if o["side"] == "BUY"]
    sell_orders = [o for o in orders if o["side"] == "SELL"]
    parts: list[str] = []
    shares_parts: list[str] = []
    if buy_orders:
        order = max(buy_orders, key=lambda o: float(o["price"]))
        price = float(order["price"])
        slice_budget = float(grid.get("slice_budget") or 0.0)
        estimated = max_affordable_shares(
            min(slice_budget, cash), price, lot_size, commission_rate, min_commission, stamp_duty_rate
        )
        parts.append(f"买 {price:.4f}")
        shares_parts.append(f"{estimated:,}")
    else:
        parts.append("买 无")
        shares_parts.append("—")
    if sell_orders:
        order = min(sell_orders, key=lambda o: float(o["price"]))
        price = float(order["price"])
        estimated = min(int(order.get("shares") or 0), held)
        parts.append(f"卖 {price:.4f}")
        shares_parts.append(f"{estimated:,}" if estimated > 0 else "—")
    else:
        parts.append("卖 无")
        shares_parts.append("—")
    return " / ".join(parts), " / ".join(shares_parts), "预算/费用/可卖量整手估算"


def build_holdings_table(
    ledgers: list[SymbolLedger],
    target: str,
    *,
    fees: tuple[float, float, float],
    lot_size: int,
) -> list[str]:
    lines = [
        "", "## 持仓与明日参考触发价表", "",
        "注：海龟55/20收盘确认、次日开盘执行；网格挂单按实际开盘撮合；跳空/除权可改变实际成交。未初始化网格等待实际开盘；无信号写无。",
        "",
        "| 标的 | 策略 | 持股数 | 成本 | 最新价 | 明日参考触发价 | 参考股数 | 说明 |",
        "| --- | --- | ---: | ---: | ---: | --- | ---: | --- |",
    ]
    for ledger in ledgers:
        last_date = ledger.last_processed_date
        closes = ledger.state.get("last_known_closes") or {}
        ticker = ledger.ticker
        close = closes.get(ticker)
        close_text = f"{close:.4f}" if close is not None else "—"
        for account in STRATEGY_ACCOUNTS:
            account_state = ledger.state["accounts"].get(account, {})
            position = (account_state.get("positions") or {}).get(ticker) or {}
            shares = int(position.get("shares") or 0)
            avg_cost = float(position.get("avg_cost") or 0.0)
            if account == "A":
                state = (account_state.get("symbol_states") or {}).get(ticker) or {}
                regime = state.get("active_regime") or "—"
                if regime == "TREND_UP":
                    trigger, estimated, note = _turtle_reference(ledger, "A", fees, lot_size)
                else:
                    trigger, estimated, note = "无", "—", f"路由 {regime}（现金持有）"
                lines.append(
                    f"| {ticker} | A 路由 | {shares:,} | {avg_cost:.4f} | {close_text} | "
                    f"{trigger} | {estimated} | {note} |"
                )
            elif account == "B1":
                trigger, estimated, note = _turtle_reference(ledger, "B1", fees, lot_size)
                lines.append(
                    f"| {ticker} | B1 海龟 | {shares:,} | {avg_cost:.4f} | {close_text} | "
                    f"{trigger} | {estimated} | {note} |"
                )
            elif account == "B2":
                trigger, estimated, note = _grid_reference(ledger, fees, lot_size)
                lines.append(
                    f"| {ticker} | B2 网格 | {shares:,} | {avg_cost:.4f} | {close_text} | "
                    f"{trigger} | {estimated} | {note} |"
                )
            elif account == "C":
                lines.append(
                    f"| {ticker} | C 死拿 | {shares:,} | {avg_cost:.4f} | {close_text} | "
                    f"无 | — | 死拿不动 |"
                )
            else:
                benchmark = ledger.state.get("benchmark") or ""
                bench_close = closes.get(benchmark)
                bench_text = f"{bench_close:.4f}" if bench_close is not None else "—"
                bench_position = (account_state.get("positions") or {}).get(benchmark) or {}
                bench_shares = int(bench_position.get("shares") or 0)
                bench_cost = float(bench_position.get("avg_cost") or 0.0)
                lines.append(
                    f"| {ticker} | D 沪深300对照 | {bench_shares:,} | {bench_cost:.4f} | {bench_text} | "
                    f"无 | — | 同本金同起点对照持有 |"
                )
    return lines


def build_performance_table(
    ledgers: list[SymbolLedger],
    target: str,
    *,
    history: Any,
    trading_dates: list[str],
) -> list[str]:
    lines = [
        "", "## 单标的策略战绩表", "",
        "| 标的 | 实盘备注 | 路由及持续日数 | "
        + " | ".join(f"{acc}累计盈亏" for acc in PERFORMANCE_ACCOUNTS)
        + " | "
        + " | ".join(f"{acc}最大回撤" for acc in PERFORMANCE_ACCOUNTS)
        + " | 累计成交 | 累计手续费 | 今日成交 |",
        "| --- | --- | --- | "
        + " | ".join(["---:"] * len(PERFORMANCE_ACCOUNTS)) + " | "
        + " | ".join(["---:"] * len(PERFORMANCE_ACCOUNTS)) + " | ---: | ---: | ---: |",
    ]
    for ledger in ledgers:
        ticker = ledger.ticker
        state = ledger.state
        a_state = ((state["accounts"].get("A", {}).get("symbol_states") or {}).get(ticker)) or {}
        regime = history.regime_for(ticker, target)
        streak = regime_streak_days(history, ticker, target, trading_dates)
        route_text = f"{regime}(第{streak}交易日)" if streak else regime
        remark = (
            f"trade_ticker={ledger.trade_ticker}（仅备注）" if ledger.trade_ticker else "-"
        )
        pnl_cells = []
        dd_cells = []
        for account in PERFORMANCE_ACCOUNTS:
            account_state = state["accounts"].get(account, {})
            capital = float(state["initial_capital"])
            equity = float(account_state.get("equity") or capital)
            pnl = equity - capital
            cum_return = float(account_state.get("nav") or 1.0) - 1.0
            pnl_cells.append(_fmt_amount_pct(pnl, cum_return))
            max_dd = float(account_state.get("max_drawdown") or 0.0)
            peak = float(account_state.get("peak_equity") or capital)
            dd_cells.append(_drawdown_cell(max_dd * peak, max_dd))
        trades = [t for t in ledger.trades]
        today_trades = [t for t in trades if t["date"] == target]
        total_fees = math.fsum(
            float(t["commission"]) + float(t["stamp_duty"]) for t in trades
        )
        lines.append(
            f"| {ticker} | {remark} | {route_text} | "
            + " | ".join(pnl_cells) + " | "
            + " | ".join(dd_cells) + " | "
            f"{len(trades):,} | {total_fees:,.2f} | {len(today_trades):,} |"
        )
    return lines


def build_and_save_summary(
    config: Mapping[str, Any],
    watchlist: Mapping[str, Any],
    target: str,
    *,
    now: Any = None,
) -> dict[str, Any]:
    ledgers = load_symbol_ledgers(config, watchlist)
    output_dir = Path(config["output_dir"])
    fees = (
        float(config["account_defaults"]["commission_rate"]),
        float(config["account_defaults"]["min_commission"]),
        float(config["account_defaults"]["stamp_duty_rate"]),
    )
    lot_size = int(config["account_defaults"]["lot_size"])

    series = compute_portfolio_series(ledgers)
    daily_rows = [row for account in ACCOUNT_IDS for row in series[account]]
    (output_dir / "summary_daily.csv").write_text(
        render_csv(
            SUMMARY_DAILY_COLUMNS, daily_rows,
            key=lambda row: (row["date"], row["account"]),
        ),
        encoding="utf-8", newline="",
    )

    last_rows = {
        account: series[account][-1] for account in ACCOUNT_IDS if series[account]
    }
    buy_stats = _buy_stats(ledgers, target)

    incomplete = [
        ledger.ticker for ledger in ledgers if ledger.last_processed_date != target
    ]
    missing_ledgers = sorted(set(watchlist["active"]) - {l.ticker for l in ledgers})
    incomplete = sorted(set(incomplete) | set(missing_ledgers))

    generated = (now or None)
    generated_text = generated.isoformat(timespec="seconds") if generated is not None else ""

    lines = [
        "# sector_paper_sim 组合总账",
        "",
        f"- 目标交易日 {target}",
        f"- 在跟 active 标的 {len(watchlist['active'])} 只，其中已入账 {len(ledgers)} 只",
        f"- 生成时间 {generated_text}",
    ]
    if incomplete:
        lines.append(
            f"- **总账不完整**：以下标的未推进到 {target}（缺行情/门禁/失败），"
            f"不做虚假完整总账：{'、'.join(incomplete)}"
        )
    else:
        lines.append(f"- 数据完整性：全部 active 标的已推进到 {target}")
    lines.extend([
        "",
        "口径：日收益=当日所有 active 标的投资盈亏之和/同一范围期初资产之和；"
        "所有 active 标的（含空仓、TRAP_OFF、TRANSITION）计入当日期初分母，现金属于组合资产；"
        "新标的期初为投入本金；退出或换本金不是亏盈；日收益连乘；累计金额为各日投资盈亏之和；"
        "无在跟资金保持前日净值并说明。D 为同本金同起点沪深300对照，不与其他策略相加。",
        "",
        "## 组合汇总（A/B1/B2/C/D）",
        "",
        "| 账户 | 在跟数量 | 总资产 | 持仓市值 | 仓位 | 当日买单数 | 现金支出(含费) | "
        "日盈亏 | 日收益 | 累计盈亏 | 累计收益 | 净值 | 最大回撤 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for account in ACCOUNT_IDS:
        row = last_rows.get(account)
        if row is None:
            lines.append(
                f"| {account} | 0 | 0.00 | 0.00 | — | 0 | 0.00 | 0.00 | — | 0.00 | — | "
                "1.000000 | — |"
            )
            continue
        # 总资产/持仓市值取目标日各标的快照之和；仅统计当日仍在跟的标的。
        asset_total = 0.0
        market_total = 0.0
        for ledger in ledgers:
            rows = [
                r for r in ledger.nav_rows
                if r["account"] == account and r["date"] == target
            ]
            if rows:
                asset_total += float(rows[0]["equity"])
                market_total += float(rows[0]["market_value"])
        weight = market_total / asset_total if asset_total else 0.0
        daily_pnl = float(row["pnl_amount"])
        daily_return = float(row["daily_return"])
        cum_pnl = float(row["cum_pnl_amount"])
        cum_return = float(row["cum_return"])
        nav = float(row["nav"])
        max_dd = float(row["max_drawdown"])
        buy_count, buy_cash_out = buy_stats.get(account, (0, 0.0))
        lines.append(
            f"| {account} | {row['tracked_count']} | {asset_total:,.2f} | {market_total:,.2f} | "
            f"{weight:.2%} | {buy_count} | {buy_cash_out:,.2f} | "
            f"{_fmt_amount_pct(daily_pnl, daily_return)} | "
            f"{_fmt_amount_pct(cum_pnl, cum_return)} | {nav:.6f} | {max_dd:.2%} |"
        )
    lines.extend(
        f"- 备注：账户 {account} 当日无在跟资金，保持前日净值"
        for account, row in last_rows.items() if row["note"]
    )

    history = load_regime_history(config["upstream_paths"]["regime_history_file"])
    trading_dates = load_trade_calendar(config["upstream_paths"]["trade_calendar_dir"])
    lines.extend(build_performance_table(
        ledgers, target, history=history, trading_dates=trading_dates,
    ))
    lines.extend(build_holdings_table(ledgers, target, fees=fees, lot_size=lot_size))
    lines.append("")

    (output_dir / "summary_latest.md").write_text(
        "\n".join(lines), encoding="utf-8", newline="\n"
    )
    return {
        "target": target,
        "incomplete": incomplete,
        "ledgers": [ledger.ticker for ledger in ledgers],
        "last_rows": {account: dict(row) for account, row in last_rows.items()},
    }
