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
import re
from typing import Any, Mapping, Sequence

from src.data_loader import (
    build_forward_adjusted_daily,
    load_market_bundle,
    load_regime_history,
    load_symbol_config,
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
from src.strategies import (
    TurtleConfig,
    TurtleSignal,
    compute_symbol_indicators,
    evaluate_turtle_signal,
    max_affordable_shares,
)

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


def load_pending_exit_ledgers(
    config: Mapping[str, Any], watchlist: Mapping[str, Any],
) -> list[SymbolLedger]:
    """已退出 active 但同日尚未归档的账本（退出冻结推迟至下一未记账交易日）。

    目标日已完成记账的退出标的同日不归档，其当日已记账收益与统计仍须计入组合
    历史、总资产与各表；此处从 output_dir 读取这些未归档退出标的的账本。
    """
    output_dir = Path(config["output_dir"])
    ledgers: list[SymbolLedger] = []
    if not output_dir.is_dir():
        return ledgers
    for symbol_dir in sorted(output_dir.iterdir()):
        ticker = symbol_dir.name
        if not symbol_dir.is_dir() or ticker in watchlist["active"]:
            continue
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


def load_archived_ledgers(
    config: Mapping[str, Any], watchlist: Mapping[str, Any],
) -> list[SymbolLedger]:
    """已归档轮次（退出/改本金/残缺轮）账本，用于组合总账保留历史日、不倒改历史。

    同一标的各轮按 (<start>_<end>, 归档序号, 目录名) 升序排列（目录名
    <start>_<end>[-N]，-N 为同一起算范围的归档顺序），保证同一起算日的多轮
    重叠时取最近归档的一轮（与 summary_daily.csv 已有口径一致）。目录名不符合
    上述格式的目录跳过，不参与组合历史。
    """
    rounds_dir = Path(config["archive_dir"]) / "rounds"
    ledgers: list[SymbolLedger] = []
    if not rounds_dir.is_dir():
        return ledgers
    round_name_pattern = re.compile(r"^(\d{4}-\d{2}-\d{2}_\d{4}-\d{2}-\d{2})(?:-(\d+))?$")
    for ticker_dir in sorted(p for p in rounds_dir.iterdir() if p.is_dir()):
        rounds: list[tuple[str, int, Path]] = []
        for round_dir in ticker_dir.iterdir():
            if not round_dir.is_dir() or not (round_dir / "state.json").is_file():
                continue
            match = round_name_pattern.fullmatch(round_dir.name)
            if match is None:
                continue
            base = match.group(1)
            seq = int(match.group(2)) if match.group(2) else 1
            rounds.append((base, seq, round_dir))
        for _base, _seq, round_dir in sorted(rounds, key=lambda item: (item[0], item[1], item[2].name)):
            ticker = ticker_dir.name
            info = watchlist["symbols"].get(ticker, {})
            ledgers.append(
                SymbolLedger(
                    ticker=ticker,
                    name=str(info.get("name") or ""),
                    trade_ticker=info.get("trade_ticker"),
                    state=load_state_json(round_dir / "state.json"),
                    nav_rows=read_csv_rows(round_dir / "nav_daily.csv", NAV_CSV_COLUMNS),
                    trades=read_csv_rows(round_dir / "trades.csv", TRADES_CSV_COLUMNS),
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


def compute_portfolio_series(
    ledgers: list[SymbolLedger],
) -> dict[str, list[dict[str, Any]]]:
    """Portfolio daily ledger per account: begin assets, P&L, chained nav, max drawdown.

    ledgers 为当前轮与已归档轮的全部账本：已退出/改本金标的的历史日仍按其归档轮
    数据计入组合历史；轮次切换（另起一轮）时该标的期初重新取新轮投入本金。
    """
    series: dict[str, list[dict[str, Any]]] = {}
    for account in ACCOUNT_IDS:
        rows_by_date = _index_account_rows(ledgers, account)
        all_dates = sorted(rows_by_date)
        nav = 1.0
        peak_nav = 1.0
        max_drawdown = 0.0
        cum_pnl = 0.0
        prev_equity: dict[str, tuple[SymbolLedger, float]] = {}
        account_rows: list[dict[str, Any]] = []
        for trade_date in all_dates:
            begin_sum = 0.0
            pnl_sum = 0.0
            tracked = 0
            day_rows = rows_by_date[trade_date]
            for ticker in sorted(day_rows):
                ledger, row = day_rows[ticker]
                equity = float(row["equity"])
                saved = prev_equity.get(ticker)
                if saved is not None and saved[0] is ledger:
                    begin = saved[1]
                else:
                    # 新轮首日记账：期初为该轮投入本金（退出/改本金不是亏盈）。
                    begin = ledger.initial_capital
                begin_sum += begin
                pnl_sum += equity - begin
                prev_equity[ticker] = (ledger, equity)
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


def _closing_turtle_signal(
    bundle: Any, ticker: str, last_date: str | None, held_shares: int,
) -> Any:
    """基于截至最后记账日收盘的复权行情计算次日开盘执行的海龟参考信号。

    与引擎次日开盘的 evaluate_turtle_signal 同口径：55/20 收盘确认；
    次日 T+1 解除限制，全部持仓可卖。数据不可得时返回 None。
    """
    if bundle is None or not last_date:
        return None
    try:
        bars = bundle.bars[ticker]
        dates = bars["date"].tolist()
        end = bisect_right(dates, last_date)
        if end == 0:
            return None
        turtle_config = TurtleConfig.from_mapping(bundle.config["strategies"]["turtle"])
        atr_window = int(bundle.config["strategies"]["grid"]["atr_window"])
        window = max(
            turtle_config.entry_lookback, turtle_config.exit_lookback, atr_window
        ) + 1
        history = bars.iloc[max(0, end - window):end]
        adjusted = build_forward_adjusted_daily(
            history,
            split_events=bundle.splits[ticker],
            dividend_events=bundle.dividends[ticker],
            cutoff_date=last_date,
        )
        indicators = compute_symbol_indicators(adjusted, turtle_config, atr_window)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError):
        return None
    return evaluate_turtle_signal(indicators, held_shares, held_shares)


def _turtle_reference(
    ledger: SymbolLedger, account: str, fees: tuple[float, float, float], lot_size: int,
    bundle: Any = None,
) -> tuple[str, str, str]:
    """Return (参考触发价, 参考股数, 说明) for a turtle-style account.

    停牌日引擎写入的 pending_turtle 优先；正常交易日收盘后基于截至最后记账日
    收盘的行情计算 55/20 收盘确认参考信号（次日开盘执行口径）。
    """
    state = ledger.state["accounts"].get(account, {})
    symbol_states = state.get("symbol_states") or {}
    strategy = symbol_states.get(ledger.ticker) or {}
    intent = strategy.get("pending_turtle")
    if intent is not None and not hasattr(intent, "side"):
        intent = TurtleSignal(side=intent["side"], trigger_price=float(intent["trigger_price"]))
    position = (state.get("positions") or {}).get(ledger.ticker) or {}
    shares = int(position.get("shares") or 0)
    equity = float(state.get("equity") or 0.0)
    cash = float(state.get("cash") or 0.0)
    commission_rate, min_commission, stamp_duty_rate = fees
    if intent is None:
        intent = _closing_turtle_signal(bundle, ledger.ticker, ledger.last_processed_date, shares)
    if intent is not None:
        trigger = float(intent.trigger_price)
        if intent.side == "BUY":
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
    lines = [
        "", "## 持仓与明日参考触发价表", "",
        "注：海龟55/20收盘确认、次日开盘执行；网格挂单按实际开盘撮合；跳空/除权可改变实际成交。未初始化网格等待实际开盘；无信号写无。",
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
                        ledger, "A", sym_fees, sym_lot_size, bundle_for(ticker)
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
                    ledger, "B1", sym_fees, sym_lot_size, bundle_for(ticker)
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
            dd_cells.append(_drawdown_cell(_max_drawdown_amount(ledger, account), max_dd))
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
    deferred_new: Sequence[str] = (),
) -> dict[str, Any]:
    deferred_new_set = set(deferred_new)
    ledgers = sorted(
        [
            *load_symbol_ledgers(config, watchlist),
            # 同日未归档退出标的：其历史账本仍计入组合序列与各表，不丢当日已记账收益。
            *load_pending_exit_ledgers(config, watchlist),
        ],
        key=lambda ledger: ledger.ticker,
    )
    archived_ledgers = load_archived_ledgers(config, watchlist)
    all_ledgers = [*archived_ledgers, *ledgers]
    output_dir = Path(config["output_dir"])
    fees = (
        float(config["account_defaults"]["commission_rate"]),
        float(config["account_defaults"]["min_commission"]),
        float(config["account_defaults"]["stamp_duty_rate"]),
    )
    lot_size = int(config["account_defaults"]["lot_size"])

    series = compute_portfolio_series(all_ledgers)
    daily_rows = [row for account in ACCOUNT_IDS for row in series[account]]
    # 合并既有 summary_daily.csv：历史日期行保持原样，不因退出/改本金归档被倒改。
    summary_csv_path = output_dir / "summary_daily.csv"
    previous_summary_rows = read_csv_rows(summary_csv_path, SUMMARY_DAILY_COLUMNS)
    summary_csv_path.write_text(
        render_csv(
            SUMMARY_DAILY_COLUMNS, daily_rows, previous_rows=previous_summary_rows,
            key=lambda row: (row["date"], row["account"]),
        ),
        encoding="utf-8", newline="",
    )

    last_rows = {
        account: series[account][-1] for account in ACCOUNT_IDS if series[account]
    }
    previous_last: dict[str, dict[str, str]] = {}
    for row in previous_summary_rows:
        previous_last[row["account"]] = row
    indexed_rows = {
        account: _index_account_rows(all_ledgers, account) for account in ACCOUNT_IDS
    }
    buy_stats = _buy_stats(ledgers, target)

    incomplete = [
        ledger.ticker for ledger in ledgers if ledger.last_processed_date != target
    ]
    missing_ledgers = sorted(set(watchlist["active"]) - {l.ticker for l in ledgers})
    # 退出后恢复等场景：目标日已由最近归档轮完成（恢复自下一未记账交易日生效），
    # 不误报未完成；归档轮序列按归档顺序排列，同标的最后一轮即最近一轮。
    latest_archived: dict[str, SymbolLedger] = {}
    for ledger in archived_ledgers:
        latest_archived[ledger.ticker] = ledger
    still_missing = [
        ticker for ticker in missing_ledgers
        if ticker not in deferred_new_set
        and not (
            ticker in latest_archived
            and (latest_archived[ticker].last_processed_date or "") >= target
        )
    ]
    incomplete = sorted(set(incomplete) | set(still_missing))

    generated = (now or None)
    generated_text = generated.isoformat(timespec="seconds") if generated is not None else ""

    lines = [
        "# sector_paper_sim 组合总账",
        "",
        f"- 目标交易日 {target}",
        f"- 在跟 active 标的 {len(watchlist['active'])} 只，"
        f"其中已入账 {len(watchlist['active']) - len(incomplete) - len(deferred_new_set)} 只",
        f"- 生成时间 {generated_text}",
    ]
    if incomplete:
        lines.append(
            f"- **总账不完整**：以下标的未推进到 {target}（缺行情/门禁/失败），"
            f"不做虚假完整总账：{'、'.join(incomplete)}"
        )
    else:
        lines.append(f"- 数据完整性：全部 active 标的已推进到 {target}")
    if deferred_new_set:
        lines.append(
            f"- 备注：新增标的 {'、'.join(sorted(deferred_new_set))} 目标日组合已完成记账，"
            "推迟至下一未记账交易日起算建账，本日不计入"
        )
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
        "日盈亏(金额/%) | 累计盈亏(金额/%) | 净值 | 最大回撤 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    extra_notes: list[str] = []
    for account in ACCOUNT_IDS:
        row = last_rows.get(account)
        if row is None:
            prev = previous_last.get(account)
            if prev is not None:
                # 全部标的退出且无归档行可算：保留历史，净值保持前值。
                lines.append(
                    f"| {account} | 0 | 0.00 | 0.00 | — | 0 | 0.00 | "
                    f"+0.00 (+0.00%) | {float(prev['cum_pnl_amount']):+,.2f} "
                    f"({float(prev['cum_return']):+.2%}) | {float(prev['nav']):.6f} | "
                    f"{float(prev['max_drawdown']):.2%} |"
                )
                extra_notes.append(
                    f"- 备注：账户 {account} 当前无在跟资金，总账保持前日净值 "
                    f"{float(prev['nav']):.6f}（数据截至 {prev['date']}）"
                )
            else:
                lines.append(
                    f"| {account} | 0 | 0.00 | 0.00 | — | 0 | 0.00 | "
                    "+0.00 (+0.00%) | +0.00 (+0.00%) | 1.000000 | — |"
                )
            continue
        actual_date = row["date"]
        if actual_date != target and not ledgers:
            # 全部标的已退出：无在跟资金，保持前日净值并如实说明。
            lines.append(
                f"| {account} | 0 | 0.00 | 0.00 | — | 0 | 0.00 | "
                f"+0.00 (+0.00%) | {float(row['cum_pnl_amount']):+,.2f} "
                f"({float(row['cum_return']):+.2%}) | {float(row['nav']):.6f} | "
                f"{float(row['max_drawdown']):.2%} |"
            )
            extra_notes.append(
                f"- 备注：账户 {account} 当前无在跟资金，总账保持前日净值 "
                f"{float(row['nav']):.6f}（数据截至 {actual_date}）"
            )
            continue
        # 总资产/持仓市值/仓位与日盈亏、净值取同一实际记账日期的数据，滞后时不输出矛盾的 0.00。
        asset_total = 0.0
        market_total = 0.0
        for _ledger, nav_row in indexed_rows[account].get(actual_date, {}).values():
            asset_total += float(nav_row["equity"])
            market_total += float(nav_row["market_value"])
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
        if actual_date != target:
            extra_notes.append(
                f"- 备注：账户 {account} 数据滞后，总资产/持仓市值/仓位按实际记账日 "
                f"{actual_date} 口径（目标交易日 {target}）"
            )
    lines.extend(
        f"- 备注：账户 {account} 当日无在跟资金，保持前日净值"
        for account, row in last_rows.items() if row["note"]
    )
    lines.extend(extra_notes)

    history = load_regime_history(config["upstream_paths"]["regime_history_file"])
    trading_dates = load_trade_calendar(config["upstream_paths"]["trade_calendar_dir"])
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
        "incomplete": incomplete,
        "ledgers": [ledger.ticker for ledger in ledgers],
        "last_rows": {account: dict(row) for account, row in last_rows.items()},
    }
