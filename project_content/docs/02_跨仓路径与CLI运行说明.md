# 02｜跨仓路径解析与 CLI 运行说明（V4）

> 配置文件：[sim_config.json](../config/sim_config.json) ｜ 执行入口：[run_daily_sim.py](../src/run_daily_sim.py) ｜ 规则口径：[01_撮合与切换确定性规则.md](01_撮合与切换确定性规则.md)（含 V4 冲突说明节）

---

## 一、运行目录与路径解析

V4 起 `sim_config.json` 顶层新增三个运行目录键，正式默认分别为仓根 `configs/`、`output/`、`archive/`；测试配置 `sim_config.upgrade_test.json`（本地保留、不入库，见 `.gitignore`）将三者指向隔离测试盘：

```json
{
  "benchmark": "159330.SZ",
  "configs_dir": "configs",
  "output_dir": "output",
  "archive_dir": "archive",
  "upstream_paths": { "...5 项上游路径，同级仓库相对路径..." },
  "account_defaults": { "initial_capital": 100000.0, "lot_size": 100,
                        "commission_rate": 0.00005, "min_commission": 0.1,
                        "stamp_duty_rate": 0.0, "dividend_reinvest": true },
  "strategies": { "turtle": {...}, "grid": {...} }
}
```

1. `upstream_paths` 与三个运行目录均相对仓根解析（配置位于 `<repo>/project_content/config/` 时仓根取 `<repo>`，否则取配置文件所在目录），不依赖 `cwd`。
2. 每标的参数文件 `configs_dir/<ticker>.json` 只存 `ticker/start_date/initial_capital/commission_rate/min_commission/stamp_duty_rate/lot_size/dividend_reinvest`；缺配置自动按共享默认值创建；`status`/`trade_ticker` 运行期直接读 watchlist，不入标的配置。
3. 输出结构：`output_dir/<ticker>/{state.json, nav_daily.csv, trades.csv, nav_latest.md, history/}` + `output_dir/summary_daily.csv` + `output_dir/summary_latest.md`；旧轮归档于 `archive_dir/rounds/<ticker>/<起算日>_<末日>[_序号]/`。
4. 严禁硬编码个人机器路径入库；`sim_config.upgrade_test.json` 含本机测试盘绝对路径，因此不进 Git 追踪。

---

## 二、CLI 参数与标准运行命令（对应 `run_daily_sim.py` `build_arg_parser`）

| 参数 | 说明 |
| --- | --- |
| `--config <path>` | 模拟配置路径（默认 `project_content/config/sim_config.json`） |
| `--as-of YYYY-MM-DD` | 截止交易日（默认按北京时间与 BS-01 日历取最新完成交易日；当日为交易日且未过北京时间 15:30 时不推进当日） |
| `--from-scratch` | 忽略检查点，从本轮起算日重放并覆盖输出 |
| `--dry-run` | 只计算并输出终端摘要，不写任何文件（configs/output/archive 均不落盘） |

V4 已废除参数：`--mode`、`--allow-lag`、`--output-dir`（输出目录由配置承载）。

```powershell
# 1. 帮助
python project_content/src/run_daily_sim.py --help

# 2. 正式日频推进（统一入口：循环 active 标的、独立记账、组合总账）
python project_content/src/run_daily_sim.py --as-of $targetDate
if ($LASTEXITCODE -ne 0) { throw 'Paper Sim daily step failed; stop this run' }

# 3. 只读演练（不落盘）
python project_content/src/run_daily_sim.py --as-of $targetDate --dry-run

# 4. 全量测试
python -m pytest -q
```

---

## 三、运行行为要点

1. **启停**：`watchlist.json` 的 `status` 是唯一开关；active 标的逐只记账，archived 跳过；非 active 但存在旧账本的标的自动归档（不造卖单、不倒改历史）。
2. **同日幂等**：检查点 `last_processed_date >= 目标日` 的标的自动跳过，账本字节不变。
3. **缺数据**：行情截止早于目标日的标的停止记账并在 `summary_latest.md` 标注"总账不完整"，不以旧价格推进；补齐数据后重跑即续上。
4. **退出/恢复/改本金**：退出轮按起止日期移入 `archive_dir/rounds/<ticker>/`；恢复或改本金另起一轮（起算日回写为新一轮首个记账日）。
5. **跨仓协同顺序**：先 Radar（数据刷新、路由记录、看板），再 QuantData/Paper Sim。任一上游非零退出即停止本轮。
