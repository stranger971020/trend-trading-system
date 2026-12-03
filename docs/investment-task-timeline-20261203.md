# 投资相关任务时间线（as of 2026-12-03）

> 时区：北京时间。默认“工作日”，特别标注的除外。
> 本表只列当前生效任务；已暂停/已删除单列在最后。

## 一、凌晨：数据与模型底座

| 时间 | 任务 | 产物/推送 | 依赖的数据/源 |
|---|---|---|---|
| **00:10** | `data_refresh.py` | `stock_daily`、`sw_index_daily`、`sw_l2_index_daily`、`margin_cache`（逐日回补近30天缺口/融券字段）、`moneyflow_cache`、`etf_share`、`etf_daily`；V4/V5 特征矩阵；日志 | Tushare `trade_cal/daily/fund_share/fund_daily/margin_detail`；AKShare 指数；东财资金流；约 65 分钟（到 01:15 左右） |
| **02:02** | `daily_bot_doc_check.py`（全量） | 健康检查状态、运维手册、TG 摘要 | 各任务日志、DB、cron、launchd、`schedules.json`；**支撑性**，不产出投资信号 |
| **02:45** | `v6_daily_pipeline.py --telegram --deploy` | `reports/v6_daily/v6_daily_<D>.html/json`；TG 日报；GitHub Pages；模型 mtime≥7 天时重训 | `stock_daily`、V4/V5、模型 pkl、`risk_state.json`、`etf_share`、`sw_index_daily`、`margin_cache`、情绪/决策卡 |
| **03:00（每月1日）** | `policy-signal app.run selfcheck` | 18 项自检日志（当前 18/18） | 政策 DB、事件库、归档、源健康 |

## 二、早间：新闻、数据校验、盘前

| 时间 | 任务 | 产物/推送 | 依赖的数据/源 |
|---|---|---|---|
| **07:15** | `journal_bot.py sync --nudge` | 复盘结果回填/渲染/催办；`records/`、`ledger.json` | 复盘 records、行情、ledger；daemon 可能同时 sync（幂等） |
| **08:30** | `news_daily.sh`（Hermes **no_agent**） | `raw/articles/groundapi/<D>_*.md` 7 主题 digest；stdout 本地 | 财联社/东财快讯、GroundAPI、Ollama 归纳；旧新闻 agent job 已暂停 |
| **08:35** | `national_team_updater.py --verify` | 份额新鲜度/缺口/核心池 8/8 日志；失败 exit 2 | `etf_share`、`etf_daily`、`sw_index_daily` 交易日历 |
| **09:15** | `policy-signal app.run preflight` | 源探活日志；无 TG | 7 个官方直抓源 |
| **09:17** | `refresh_t1_shares.py`（T+1 复核） | 修订/切日提示 TG；`etf_share_ingest`、`etf_share`、`nt_shares_szse.json` | SSE/SZSE 份额、`quant_data.json`、dashboard 缓存、晚间价格基准 |
| **09:20** | `preopen_discipline.py` | **盘前纪律卡 TG**（仓位/持仓/出场/预案 + 两融环境；T 日未就绪只报 asof、不降级） | 最新 V6 JSON、`policy/latest.json`、`data/ledger.json`、`data/account.json`、腾讯实时、`margin_cache` |
| **09:20** | `intraday_monitor_bot.py`（launchd） | 预案触发 TG、15:00 收工总结、`intraday_monitor_<D>.log` | 腾讯/新浪指数实时、预案规则；30 秒轮询至 15:00；普通模式（12-04 起） |
| **08:10 / 18:20** | `data/refresh_broad_inputs.py` | 幂等补齐 88 只全宽基 ETF 份额/行情 + 全市场主力流；供 P3/拥挤信号；缺最新已完成交易日 exit 2 | Tushare `fund_share`/`fund_daily`/`moneyflow`（2015+，回看10日） |
| **08:05 / 08:35 / 09:05** | `refresh_margin.py`（T+1 两融刷新） | 抓 T 日两融（最新完整日必须==看板数据日 D）→ 刷新看板 ⑩ + 行业流向 + 重渲染/发布；**未就绪 exit 2，不降级** | Tushare `margin_detail`（交易所/东财/中证数据 T 日晚间实测均只有 T-1）；`margin_cache` |
| **08:50** | `dashboard_health.py --phase preopen` | **开盘前自检 TG（仅异常）**：V6 02:45、要闻 08:30 是否产出（过了点无自动重试）；09:17 能救的份额/主力只降级提示 | V6 摘要、`news_digest`、`quant_data.json`；在 09:17 T+1 复核之前 |
| **09:25** | `dashboard_health.py --phase morning` | **盘前复核 TG（仅异常）**：09:17 后仍缺沪市/主力/深市 → 必须在开盘前人工处理 | `quant_data.json`、`dashboard_investment.html`、`verify_quant.py`；09:17 T+1 复核之后、09:30 开盘之前 |

## 三、盘中：政策卡 + 国家队/主力资金代理 + 风险预案

| 时间 | 任务 | 产物/推送 | 依赖的数据/源 |
|---|---|---|---|
| **09:45** | policy intraday `0945` | 政策卡（**仅新 L1/L2**） | 政策 DB/事件、官方/转载源 |
| **10:01 / 10:31 / 11:01 / 11:31 / 13:31 / 14:01 / 14:31 / 15:01** | `national_team_intraday.py` | **每半小时一条主力资金代理更新（8 条/日）**；方向变化加 🚨；11:30/15:00 标注「午间/收盘」；附新浪 ETF 超大单排行（标注覆盖数，非全池合计）与 30min Δ；`state`、`snapshots.jsonl` | 腾讯 8+3 ETF 实时/m30 20日基线、IOPV、价格/VWAP、成交额；新浪 `MoneyFlow.ssl_bkzj_ssggzj` 超大单排行（r0_net top100 双向，仅上榜 ETF）；东财分钟流不可用时以此为准 |
| **10:30 / 11:30 / 13:30 / 14:30 / 15:30** | policy intraday `1030/1130/1330/1430/1530` | 政策卡（**仅新 L1/L2**） | 政策 DB/事件、官方/转载源 |
| **15:00** | `intraday_monitor_bot` 收工 | 收工总结 TG | 当日指数、预案状态 |

> 盘中代理 cron 的 13:01 / 15:31 由脚本跳过；有效时点是上表 8 个。
> 11:30/15:00 只是 8 个时点中的两个（标注「午间/收盘」）；**每个时点都推送**，方向变化加 🚨。2026-12-04 起自动。

## 四、盘后/晚间：政策、晚报、复盘、补抓、T+1

| 时间 | 任务 | 产物/推送 | 依赖的数据/源 |
|---|---|---|---|
| **15:30** | policy intraday `1530` | 政策卡（仅新） | 政策 DB/事件 |
| **17:30** | policy EOD `--no-push` | `policy/latest.json`、政策页面、`daily_state`/`verdicts`；**不单独推 TG** | 官方/转载源、政策 DB、市场数据 |
| **18:30** | `run_quant_ratio.sh quant`（含资金拥挤度） + `dashboard_evening_summary.py` | **一条「投资晚报（收盘复盘）」**：①今日盘面 ②盘中主力资金代理 ③早间计划 vs 实际 ④今日政策/要闻 ⑤明日关注；`quant_data.json`、`dashboard_investment.html`、`history/`、git/Pages；**刷新链内联 `dashboard_health.py --phase evening`（异常才推）** | 18:30 collect（东财/Tushare 回退/ETF/新闻/两融）、`policy/latest.json`、最新 V6 JSON（前一日）、腾讯指数、`national_team_intraday` state/snapshots、`intraday_monitor_<D>.log`、news digest；`QUANT_NO_PUSH=1` |
| **20:00–23:59** | journal daemon `maybe_scheduled` | 复盘提醒 TG（幂等） | `reminder_state.json`、records、TG；20:00 cron 已删，daemon 独立负责 |
| **21:30** | `backfill_quant_flow.py` | 主力资金补抓/看板数据更新；**内联 `dashboard_health.py --phase backfill`（仍缺才推）** | 东财主力流 → Tushare 同口径回退、`quant_data.json`；已有数据零成本退出 |
| **22:17** | `refresh_t1_shares.py`（T+1 初抓） | 沪深 ETF 份额、`etf_share_ingest`、`nt_shares_szse.json`、看板更新/信号 | SSE/SZSE 份额、`quant_data.json`、dashboard 缓存；写入趋势库 D 日份额，次日 09:17 复核 |
| **23:30** | `dashboard_health.py --phase final` | **投资看板终检 TG（仅异常）**：覆盖 ①-⑩ 全部模块的新鲜度/完整性（ETF、主力、要闻、信号、V6、政策、情绪、浮盈保护、量化活跃度/持仓、两融）+ 渲染/verify；18:30 与 21:30 已内联自检（`evening`/`backfill`），这是最后一道网 | `quant_data.json`、`dashboard_investment.html`、V6 摘要、`policy/latest.json`、`cache/quant_activity.json`、`cache/quant_holdings.json` |

## 五、周期任务

| 周期 | 时间 | 任务 | 产物/依赖 |
|---|---|---|---|
| 周一至周六 | **09:17 / 22:17** | T+1 份额初抓/复核 | 同上；周六可能零成本 |
| 每日 | **08:30** | 新闻 no_agent | 同上；周末也跑 |
| 每日 | **18:30** | 投资晚报 | 同上；周末脚本可能用最近交易日数据 |
| 每周六 | **09:00** | policy weekly | 政策周报 |
| 每月1日 | **03:00** | policy selfcheck | 18 项自检 |
| 每 7 天（mtime≥7d） | 02:45 管道内 | V6 模型重训 | 模型 pkl、V4/V5 |

## 六、已暂停 / 已删除

| 任务 | 状态 | 替代 |
|---|---|---|
| Hermes 盘中主力心跳 `eea00a2f0fc4`（10/11/14/15） | **paused** | 每半小时主力资金代理更新（8 条/日，方向变化加 🚨） |
| Hermes 18:30 看板 agent `a1b2c3d4e5f6` | **paused** | 系统 cron + `dashboard_evening_summary.py` |
| Hermes 新闻 agent `a4d70e50199b` | **paused** | `news_daily.sh` no_agent |
| 复盘 20:00 cron | **已删** | journal daemon `maybe_scheduled` |
| 17:40 政策看板重渲染 | **已删** | 18:30 晚报/看板统一渲染 |
| 周日 `v6_weekly_retrain` cron | **已删** | 02:45 管道按 mtime 周度重训 |
| 旧「晚报 7 段盒子」 | **已改版** | 收盘复盘（今日实际 + 盘中主力代理 + 计划vs实际） |

## 七、数据依赖主链

```
Tushare/AKShare/东财 ──> 00:10 data_refresh ──> stock_daily / etf_share / V4-V5
                                                   ├─> 02:45 V6 日报/国家队雷达
                                                   └─> 18:30 晚报/看板

SSE/SZSE 交易所份额 ──> 22:17 初抓 + 09:17 复核 ──> etf_share / etf_share_ingest
                                                   └─> 次日 02:45 V6 国家队 asof

腾讯实时/m30 ──> 09:20 盘中 bot / 10:01-15:01 主力资金代理 / 18:30 今日盘面
新浪超大单排行 ──> 10:01-15:01 主力资金代理交叉验证（仅上榜 ETF，非全市场合计）
政策官方+转载 ──> 09:45-15:30 盘中卡 / 17:30 EOD ──> policy/latest.json ──> 18:30 晚报
财联社/东财/GroundAPI/Ollama ──> 08:30 新闻 digest ──> 18:30 晚报「今日要闻」
复盘 records/ledger/account ──> 07:15 sync / 09:20 盘前卡 / 20:00 提醒
```

## 八、当前已知边界

- **东财全市场主力流**：18:30 日频与盘中分钟接口当前均可能空响应/断连；盘中“主力资金代理”是 ETF 池价量代理，不是东财“主力净流入”。新浪超大单排行是真实净额但**只覆盖进入 top100 流入/流出榜的 ETF**（实测核心池 4–5/8），是交叉验证，不能当全池或全市场合计。
- **18:30 全宽基 ETF 净申购**：沪市 T+1，18:30 仍可能显示 `—（缺沪市）`；22:17 T+1 初抓后补齐。
- **V6 时效**：当日 V6 在次日 02:45 生成；18:30 晚报里的 V6 只作为“早间计划参考”。
- **两融**：`margin_cache` 已回补 2024-01 起 674 个交易日；V4/V5 的 margin 列已按 T-1 对齐重建（覆盖率 3.3% → 70.3%）。IC 检验：margin_buy_intensity 为弱反向信号（IC≈-0.04，2026 衰减），暂不进 V6 特征池，仅作拥挤度/情绪过滤候选。`margin_cache` 只有 T+1 数据；投资看板 ⑩ 与 V6 国家队 L3 展示两融合计/5日/20日/杠杆状态；V6 02:45 的 asof 通常比行情晚约 2 个交易日。
- **盘中主力资金代理**：每半小时 8 条（10:01/10:31/11:01/11:31/13:31/14:01/14:31/15:01），2026-12-04 起自动；今天 15:01 已手动补发一条。
