# 趋势 / 反转 双轨独立：首轮结果（2026-12-03）

## 原则
两轨独立，不自动合并、不互相否决、不自动分配资金；用户自行决定反转信号出现时是否继续趋势仓。

## 定义
- **趋势轨**：momentum + breakout，不碰 reversion；trend_state/wave 过滤；候选 Top10；RANGE 只观察/30% 暴露，DOWN/PANIC 不做多。
- **反转轨**：decision card/swing + reversion；regime 过冷/恐慌、下跌、震荡时 ACTIVE；过热/上涨 WAIT。

## 首轮拆分回测（V6 现有选股按 gate_engine 拆分，5 日 sleeve，未计成本）
| 数据 | 趋势轨 CAGR/MDD/Sharpe | 反转轨 CAGR/MDD/Sharpe | 混合基线 |
|---|---|---|---|
| combined | **42.50% / -9.49% / 1.83** | 0.98% / -24.99% / 0.15 | 33.86% / -26.87% / 1.14 |
| final | 45.85% / -10.78% / 1.88 | 13.42% / -17.22% / 0.71 | 52.56% / -19.32% / 1.58 |
| prod | 18.47% / -9.95% / 1.13 | -14.28% / -24.99% / -0.55 | 3.86% / -26.87% / 0.28 |

- 趋势轨风险调整后明显优于混合/反转（combined Sharpe 1.83 vs1.14；MDD -9.5% vs-26.9%）。
- 反转轨单独很弱，尤其 prod 为负；此前混合基线靠趋势引擎撑住。
- **重要 caveat**：这是对现有 V6 混合路由“已选中交易”按引擎拆分，不是独立重训的 Top-N；趋势轨 live 模块用 per-engine 模型独立选股，需单独 OOS 验证。成本未计。

## 当前 live 快照（2026-12-02）
- 趋势轨：RANGE → WATCH，建议暴露 30%，候选来自 momentum+breakout（如白云机场/国药股份/天津港…）。
- 反转轨：震荡/轮动 → ACTIVE，仓位提示 30-60%，候选来自 decision card（四维图新/洁美科技…）。
- 两轨独立展示；不自动合并。

## 落地
- `analysis/trend_strategy.py`：momentum+breakout 模型 + trend_state 过滤。
- `analysis/reversal_strategy.py`：decision card/swing 包装。
- `analysis/strategy_split.py`：唯一快照源，`independent=True`。
- 看板 ⑪「策略分轨」；V6 HTML/TG 增加一行；晚报两行。
- 回测 `backtest/strategy_split_backtest.py`。
