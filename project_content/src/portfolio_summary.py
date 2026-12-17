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

from bisect import bisect_right
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.data_loader import (
    build_forward_adjusted_daily,
    load_market_bundle,
    load_regime_history,
    load_symbol_config,
    load_trade_calendar_from_config,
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
from src.strategies import (
    TurtleConfig,
    compute_symbol_indicators,
    max_affordable_shares,
)

STRATEGY_ACCOUNTS = ("A", "B1", "B2", "C", "D")
PERFORMANCE_ACCOUNTS = ("A", "B1", "B2", "C")
SUMMARY_DAILY_COLUMNS = (
    "date", "account", "tracked_count", "begin_assets", "pnl_amount", "daily_return",
    "nav", "cum_pnl_amount", "cum_return", "max_drawdown", "note",
)

GRID_EXEC_NOTE = "网格挂单按实际开盘撮合；跳空/除权可改变实际成交"


def _turtle_exec_note(turtle_config: TurtleConfig) -> str:
    return (
        f"海龟{turtle_config.entry_lookback}/{turtle_config.exit_lookback}"
        "收盘确认、次日开盘执行"
    )


def _turtle_window_labels(turtle_config: TurtleConfig) -> tuple[str, str]:
    return (
        f"{turtle_config.entry_lookback}日突破",
        f"{turtle_config.exit_lookback}日退出",
    )


def _configured_turtle(config: Mapping[str, Any] | None) -> TurtleConfig:
    if config is None:
        return TurtleConfig()
    try:
        return TurtleConfig.from_mapping(config["strategies"]["turtle"])
    except (AttributeError, KeyError, TypeError):
        return TurtleConfig()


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


def _index_account_rows(
    ledgers: list[SymbolLedger], account: str,
) -> dict[str, dict[str, tuple[SymbolLedger, dict[str, str]]]]:
    """nav rows indexed [date][ticker] -> (ledger, row)。

    同一标的同一日期出现多轮（如退出后恢复另起一轮）时，保留起算日更晚的轮次行；
    起算日并列时保留列表顺序更靠后的（当前轮在归档轮之后）。
    """
    index: dict[str, dict[str, tuple[SymbolLedger, dict[str, str]]]] = {}
    for ledger in ledgers:
        start = str(ledger.state.get("start_date") or "")
        for row in ledger.nav_rows:
            if row["account"] != account:
                continue
            bucket = index.setdefault(row["date"], {})
            current = bucket.get(ledger.ticker)
            if current is None or start >= str(current[0].state.get("start_date") or ""):
                bucket[ledger.ticker] = (ledger, row)
    return index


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


def _max_drawdown_amount(ledger: SymbolLedger, account: str) -> float:
    """按轮内 nav 实际历史计算最大回撤金额 min(equity - peak_equity)。

    不用 max_drawdown 比例乘当前 peak_equity：权益创新高后会放大历史回撤金额。
    """
    return min(
        (
            float(row["equity"]) - float(row["peak_equity"])
            for row in ledger.nav_rows if row["account"] == account
        ),
        default=0.0,
    )


def _turtle_reference(
    ledger: SymbolLedger, account: str, fees: tuple[float, float, float], lot_size: int,
    bundle: Any = None, turtle_config: TurtleConfig | None = None,
) -> tuple[str, str, str]:
    """常驻显示 B1 的入场突破价、退出价及各自收盘确认状态（窗口取自 turtle_config）。"""
    state = ledger.state["accounts"].get(account, {})
    position = (state.get("positions") or {}).get(ledger.ticker) or {}
    shares = int(position.get("shares") or 0)
    equity = float(state.get("equity") or 0.0)
    cash = float(state.get("cash") or 0.0)
    last_date = ledger.last_processed_date
    if turtle_config is None and bundle is not None:
        try:
            turtle_config = TurtleConfig.from_mapping(bundle.config["strategies"]["turtle"])
        except (AttributeError, KeyError, TypeError, ValueError):
            turtle_config = None
    if turtle_config is None:
        turtle_config = TurtleConfig()
    entry_label, exit_label = _turtle_window_labels(turtle_config)
    if bundle is None or not last_date:
        return f"{entry_label} —；{exit_label} —", "—", "缺少可用收盘行情，无法计算通道"
    try:
        bars = bundle.bars[ledger.ticker]
        dates = bars["date"].tolist()
        end = bisect_right(dates, last_date)
        if end == 0:
            raise ValueError("无历史日线")
        turtle_config = TurtleConfig.from_mapping(bundle.config["strategies"]["turtle"])
        entry_label, exit_label = _turtle_window_labels(turtle_config)
        atr_window = int(bundle.config["strategies"]["grid"]["atr_window"])
        window = max(turtle_config.entry_lookback, turtle_config.exit_lookback, atr_window) + 1
        history = bars.iloc[max(0, end - window):end]
        adjusted = build_forward_adjusted_daily(
            history,
            split_events=bundle.splits[ledger.ticker],
            dividend_events=bundle.dividends[ledger.ticker],
            cutoff_date=last_date,
        )
        indicators = compute_symbol_indicators(adjusted, turtle_config, atr_window)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, AttributeError):
        return f"{entry_label} 样本不足；{exit_label} 样本不足", "—", "历史样本不足或行情不可用"

    close = float(indicators.previous_close)
    parts: list[str] = []
    if indicators.entry_channel is None:
        entry_text = "样本不足"
        entry_confirmed = False
    else:
        entry = float(indicators.entry_channel)
        entry_text = f"{entry:.4f}（距现价 {(entry / close - 1):+.2%}）"
        entry_confirmed = close >= entry
    if indicators.exit_channel is None:
        exit_text = "样本不足"
        exit_confirmed = False
    else:
        exit_price = float(indicators.exit_channel)
        exit_text = f"{exit_price:.4f}（距现价 {(exit_price / close - 1):+.2%}）"
        exit_confirmed = close <= exit_price
    parts.append(f"{entry_label} {entry_text}")
    parts.append(f"{exit_label} {exit_text}")

    commission_rate, min_commission, stamp_duty_rate = fees
    if shares > 0:
        estimated = f"卖出 {shares:,}"
    elif indicators.entry_channel is not None:
        estimated_shares = max_affordable_shares(
            min(equity, cash), float(indicators.entry_channel), lot_size,
            commission_rate, min_commission, stamp_duty_rate,
        )
        estimated = f"买入 {estimated_shares:,}" if estimated_shares else "—"
    else:
        estimated = "—"
    note = (
        f"收盘 {close:.4f}；{entry_label}{'已确认' if entry_confirmed else '未确认'}；"
        f"{exit_label}{'已确认' if exit_confirmed else '未确认'}"
    )
    return "；".join(parts), estimated, note


def _grid_reference(
    ledger: SymbolLedger, account: str, fees: tuple[float, float, float], lot_size: int,
) -> tuple[str, str, str]:
    state = ledger.state["accounts"].get(account, {})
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
    config: Mapping[str, Any] | None = None,
) -> list[str]:
    turtle_config = _configured_turtle(config)
    lines = [
        "", "## 持仓与明日参考触发价表", "",
        f"注：{_turtle_exec_note(turtle_config)}；网格挂单按实际开盘撮合；"
        "跳空/除权可改变实际成交。未初始化网格等待实际开盘；无信号写无。",
        "",
        "| 标的 | 策略 | 持股数 | 成本 | 最新价 | 明日参考触发价 | 参考股数 | 说明 |",
        "| --- | --- | ---: | ---: | ---: | --- | ---: | --- |",
    ]
    bundles: dict[str, Any] = {}

    def bundle_for(ticker: str) -> Any:
        if ticker not in bundles:
            try:
                bundles[ticker] = load_market_bundle(config, ticker) if config else None
            except (OSError, ValueError, TypeError, KeyError, RuntimeError):
                bundles[ticker] = None
        return bundles[ticker]

    def lag_suffix(ledger: SymbolLedger) -> str:
        last_date = ledger.last_processed_date
        return f"（数据截至 {last_date}）" if last_date != target else ""

    symbol_params_cache: dict[str, tuple[tuple[float, float, float], int]] = {}

    def symbol_params(ticker: str) -> tuple[tuple[float, float, float], int]:
        """按标的读取 configs_dir/<ticker>.json 的实际费率/整手；缺省回退全局默认。"""
        if ticker not in symbol_params_cache:
            resolved = (fees, lot_size)
            if config and config.get("configs_dir"):
                try:
                    sym = load_symbol_config(
                        config["configs_dir"], ticker, config["account_defaults"]
                    )
                    resolved = (
                        (
                            float(sym["commission_rate"]),
                            float(sym["min_commission"]),
                            float(sym["stamp_duty_rate"]),
                        ),
                        int(sym["lot_size"]),
                    )
                except (OSError, ValueError, TypeError, KeyError):
                    resolved = (fees, lot_size)
            symbol_params_cache[ticker] = resolved
        return symbol_params_cache[ticker]

    for ledger in ledgers:
        closes = ledger.state.get("last_known_closes") or {}
        ticker = ledger.ticker
        close = closes.get(ticker)
        close_text = f"{close:.4f}" if close is not None else "—"
        sym_fees, sym_lot_size = symbol_params(ticker)
        for account in STRATEGY_ACCOUNTS:
            account_state = ledger.state["accounts"].get(account, {})
            position = (account_state.get("positions") or {}).get(ticker) or {}
            shares = int(position.get("shares") or 0)
            avg_cost = float(position.get("avg_cost") or 0.0)
            if account == "A":
                state = (account_state.get("symbol_states") or {}).get(ticker) or {}
                regime = state.get("active_regime") or "—"
                if regime == "TREND_UP":
                    trigger, estimated, note = _turtle_reference(
                        ledger, "A", sym_fees, sym_lot_size, bundle_for(ticker),
                        turtle_config=turtle_config,
                    )
                elif regime == "RANGE_GRID":
                    trigger, estimated, note = _grid_reference(ledger, "A", sym_fees, sym_lot_size)
                else:
                    trigger, estimated, note = "无", "—", f"路由 {regime}（现金持有）"
                note += lag_suffix(ledger)
                lines.append(
                    f"| {ticker} | A 路由 | {shares:,} | {avg_cost:.4f} | {close_text} | "
                    f"{trigger} | {estimated} | {note} |"
                )
            elif account == "B1":
                trigger, estimated, note = _turtle_reference(
                    ledger, "B1", sym_fees, sym_lot_size, bundle_for(ticker),
                    turtle_config=turtle_config,
                )
                note += lag_suffix(ledger)
                lines.append(
                    f"| {ticker} | B1 海龟 | {shares:,} | {avg_cost:.4f} | {close_text} | "
                    f"{trigger} | {estimated} | {note} |"
                )
            elif account == "B2":
                trigger, estimated, note = _grid_reference(ledger, "B2", sym_fees, sym_lot_size)
                note += lag_suffix(ledger)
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
    strategy_accounts = ("A", "B1", "B2")
    headers = (
        ["标的", "实盘备注", "路由及持续日数"]
        + [f"{acc}累计盈亏" for acc in PERFORMANCE_ACCOUNTS]
        + [f"{acc}最大回撤" for acc in PERFORMANCE_ACCOUNTS]
        + [f"{acc}成交笔数" for acc in strategy_accounts]
        + [f"{acc}手续费" for acc in strategy_accounts]
        + ["今日成交(A/B1/B2)"]
    )
    lines = [
        "", "## 单标的策略战绩表", "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * 3 + ["---:"] * (len(headers) - 3)) + " |",
    ]
    for ledger in ledgers:
        ticker = ledger.ticker
        state = ledger.state
        regime = history.regime_for(ticker, target)
        streak = regime_streak_days(history, ticker, target, trading_dates)
        route_text = f"{regime}(第{streak}交易日)" if streak else regime
        remark = f"trade_ticker={ledger.trade_ticker}（仅备注）" if ledger.trade_ticker else "-"
        pnl_cells: list[str] = []
        dd_cells: list[str] = []
        for account in PERFORMANCE_ACCOUNTS:
            account_state = state["accounts"].get(account, {})
            capital = float(state["initial_capital"])
            equity = float(account_state.get("equity") or capital)
            pnl_cells.append(_fmt_amount_pct(equity - capital, float(account_state.get("nav") or 1.0) - 1.0))
            max_dd = float(account_state.get("max_drawdown") or 0.0)
            dd_cells.append(_drawdown_cell(_max_drawdown_amount(ledger, account), max_dd))

        trade_counts = {account: 0 for account in strategy_accounts}
        trade_fees = {account: 0.0 for account in strategy_accounts}
        today_counts = {account: 0 for account in strategy_accounts}
        for trade in ledger.trades:
            account = trade["account"]
            if account not in trade_counts:
                continue
            trade_counts[account] += 1
            trade_fees[account] += float(trade["commission"]) + float(trade["stamp_duty"])
            if trade["date"] == target:
                today_counts[account] += 1
        cells = (
            [ticker, remark, route_text]
            + pnl_cells + dd_cells
            + [f"{trade_counts[a]:,}" for a in strategy_accounts]
            + [f"{trade_fees[a]:,.2f}" for a in strategy_accounts]
            + ["/".join(str(today_counts[a]) for a in strategy_accounts)]
        )
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def build_and_save_summary(
    config: Mapping[str, Any],
    watchlist: Mapping[str, Any],
    target: str,
    *,
    now: Any = None,
) -> dict[str, Any]:
    """Append one portfolio day from the prior summary row and today's active ledgers only."""
    output_dir = Path(config["output_dir"])
    summary_csv_path = output_dir / "summary_daily.csv"
    previous_rows = read_csv_rows(summary_csv_path, SUMMARY_DAILY_COLUMNS)
    previous_date = max((row["date"] for row in previous_rows), default=None)
    if previous_date is not None and previous_date >= target:
        raise ValueError(
            f"summary_daily.csv 已封存至 {previous_date}，不能重复或回退写入 {target}"
        )

    ledgers = sorted(load_symbol_ledgers(config, watchlist), key=lambda ledger: ledger.ticker)
    ledger_by_ticker = {ledger.ticker: ledger for ledger in ledgers}
    missing = sorted(set(watchlist["active"]) - set(ledger_by_ticker))
    if missing:
        raise ValueError(f"组合总账缺少 active 标的账本: {missing}")
    for ledger in ledgers:
        if ledger.last_processed_date != target:
            raise ValueError(
                f"{ledger.ticker} 尚未推进到 {target}，不生成不完整组合总账"
            )

    previous_by_account = {
        row["account"]: row for row in previous_rows if row["date"] == previous_date
    }

    today_rows: list[dict[str, Any]] = []
    for account in ACCOUNT_IDS:
        begin_assets = 0.0
        pnl_amount = 0.0
        for ledger in ledgers:
            today = next(
                (row for row in ledger.nav_rows if row["date"] == target and row["account"] == account),
                None,
            )
            if today is None:
                raise ValueError(f"{ledger.ticker} {account} 缺少 {target} 净值行")
            previous_symbol_rows = [
                row for row in ledger.nav_rows
                if row["account"] == account and row["date"] < target
            ]
            if previous_symbol_rows:
                previous_symbol_row = max(previous_symbol_rows, key=lambda row: row["date"])
                begin = float(previous_symbol_row["equity"])
            else:
                begin = ledger.initial_capital
            begin_assets += begin
            pnl_amount += float(today["equity"]) - begin

        previous = previous_by_account.get(account, {})
        previous_nav = float(previous.get("nav") or 1.0)
        previous_cum_pnl = float(previous.get("cum_pnl_amount") or 0.0)
        previous_max_drawdown = float(previous.get("max_drawdown") or 0.0)
        daily_return = pnl_amount / begin_assets if begin_assets > 0 else 0.0
        nav = previous_nav * (1.0 + daily_return) if begin_assets > 0 else previous_nav
        previous_peak = max(
            [1.0] + [float(r["nav"]) for r in previous_rows if r["account"] == account]
        )
        peak_nav = max(previous_peak, nav)
        current_drawdown = nav / peak_nav - 1.0 if peak_nav > 0 else 0.0
        max_drawdown = min(previous_max_drawdown, current_drawdown)
        today_rows.append({
            "date": target,
            "account": account,
            "tracked_count": len(ledgers),
            "begin_assets": begin_assets,
            "pnl_amount": pnl_amount,
            "daily_return": daily_return,
            "nav": nav,
            "cum_pnl_amount": previous_cum_pnl + pnl_amount,
            "cum_return": nav - 1.0,
            "max_drawdown": max_drawdown,
            "note": "" if ledgers else "无在跟资金，保持前日净值",
        })

    summary_csv_path.parent.mkdir(parents=True, exist_ok=True)
    summary_csv_path.write_text(
        render_csv(
            SUMMARY_DAILY_COLUMNS,
            today_rows,
            previous_rows=previous_rows,
            key=lambda row: (row["date"], row["account"]),
        ),
        encoding="utf-8",
        newline="",
    )

    return render_summary_latest(config, watchlist, target=target, now=now)


def render_summary_latest(
    config: Mapping[str, Any],
    watchlist: Mapping[str, Any],
    *,
    target: str | None = None,
    now: Any = None,
) -> dict[str, Any]:
    """Re-render summary_latest.md from the sealed CSV and current active ledgers only."""
    ledgers = sorted(load_symbol_ledgers(config, watchlist), key=lambda ledger: ledger.ticker)
    ledger_by_ticker = {ledger.ticker: ledger for ledger in ledgers}
    missing = sorted(set(watchlist["active"]) - set(ledger_by_ticker))
    if missing:
        raise ValueError(f"渲染总账缺少 active 标的账本: {missing}")

    output_dir = Path(config["output_dir"])
    summary_rows = read_csv_rows(output_dir / "summary_daily.csv", SUMMARY_DAILY_COLUMNS)
    if not summary_rows:
        raise ValueError("summary_daily.csv 为空，不能重渲染 summary_latest.md")
    latest_date = max(row["date"] for row in summary_rows)
    if target is not None and target != latest_date:
        raise ValueError(
            f"仅支持重渲染 summary_daily.csv 最新封存日期 {latest_date}，收到 {target}"
        )
    target = latest_date
    for ledger in ledgers:
        if ledger.last_processed_date != target:
            raise ValueError(
                f"{ledger.ticker} 当前状态日期 {ledger.last_processed_date} 与总账日期 {target} 不一致，不能重渲染"
            )

    last_rows = {row["account"]: row for row in summary_rows if row["date"] == target}
    missing_accounts = sorted(set(ACCOUNT_IDS) - set(last_rows))
    if missing_accounts:
        raise ValueError(f"summary_daily.csv 最新日期 {target} 缺少账户行: {missing_accounts}")
    indexed_rows = {
        account: _index_account_rows(ledgers, account) for account in ACCOUNT_IDS
    }
    buy_stats = _buy_stats(ledgers, target)
    fees = (
        float(config["account_defaults"]["commission_rate"]),
        float(config["account_defaults"]["min_commission"]),
        float(config["account_defaults"]["stamp_duty_rate"]),
    )
    lot_size = int(config["account_defaults"]["lot_size"])
    generated_text = now.isoformat(timespec="seconds") if now is not None else ""
    lines = [
        "# sector_paper_sim 组合总账",
        "",
        f"- 目标交易日 {target}",
        f"- 在跟 active 标的 {len(ledgers)} 只（空仓标的同样计入期初分母）",
        f"- 生成时间 {generated_text}",
        "- 数据完整性：全部 active 标的通过跑前全检并完成当日记账",
        "",
        "口径：日收益=当日所有 active 标的投资盈亏之和/同一范围期初资产之和；"
        "所有 active 标的（含空仓、TRAP_OFF、TRANSITION）计入当日期初分母，现金属于组合资产；"
        "新标的期初为投入本金；退出或换本金不是盈亏；日收益连乘；累计金额为各日投资盈亏之和。",
        "",
        "## 组合汇总（A/B1/B2/C/D）",
        "",
        "| 账户 | 在跟数量 | 总资产 | 持仓市值 | 仓位 | 当日买单数 | 现金支出(含费) | "
        "日盈亏(金额/%) | 累计盈亏(金额/%) | 净值 | 最大回撤 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for account in ACCOUNT_IDS:
        row = last_rows[account]
        if not ledgers:
            lines.append(
                f"| {account} | 0 | 0.00 | 0.00 | — | 0 | 0.00 | "
                f"+0.00 (+0.00%) | {float(row['cum_pnl_amount']):+,.2f} "
                f"({float(row['cum_return']):+.2%}) | {float(row['nav']):.6f} | "
                f"{float(row['max_drawdown']):.2%} |"
            )
            continue
        actual_date = target
        asset_total = 0.0
        market_total = 0.0
        for _ledger, nav_row in indexed_rows[account].get(actual_date, {}).values():
            asset_total += float(nav_row["equity"])
            market_total += float(nav_row["market_value"])
        weight = market_total / asset_total if asset_total else 0.0
        buy_count, buy_cash_out = buy_stats.get(account, (0, 0.0))
        lines.append(
            f"| {account} | {row['tracked_count']} | {asset_total:,.2f} | {market_total:,.2f} | "
            f"{weight:.2%} | {buy_count} | {buy_cash_out:,.2f} | "
            f"{_fmt_amount_pct(float(row['pnl_amount']), float(row['daily_return']))} | "
            f"{_fmt_amount_pct(float(row['cum_pnl_amount']), float(row['cum_return']))} | "
            f"{float(row['nav']):.6f} | {float(row['max_drawdown']):.2%} |"
        )

    history = load_regime_history(config["upstream_paths"]["regime_history_file"])
    trading_dates = load_trade_calendar_from_config(config)
    lines.extend(build_performance_table(
        ledgers, target, history=history, trading_dates=trading_dates,
    ))
    lines.extend(build_holdings_table(
        ledgers, target, fees=fees, lot_size=lot_size, config=config,
    ))
    lines.append("")
    (output_dir / "summary_latest.md").write_text(
        "\n".join(lines), encoding="utf-8", newline="\n"
    )
    return {
        "target": target,
        "active": [ledger.ticker for ledger in ledgers],
        "last_rows": {account: dict(row) for account, row in last_rows.items()},
    }
