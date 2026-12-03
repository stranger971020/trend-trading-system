# 趋势交易 Overlay 首轮结果（2026-12-03）

## 实现
- `analysis/trend_state.py`：trailing 趋势状态（UP_STRONG/UP_EARLY/RANGE/DOWN/PANIC）+ flow_confirmation + distribution_risk + recovery_state；两融 T+1、ETF T+1、heat 滞后；无顶/底标签。
- `backtest/trend_overlay_backtest.py`：V6 5 日 sleeve 逐日 NAV + 趋势/资金/派发 overlay（成本 15bp/边）。
- `backtest/trend_swing_nav.py`：swing 20 日 top20 逐日 NAV（2021/2023-24/2025-26）+ overlay。
- `backtest/trend_index_overlay.py`：纯沪深300趋势基线（MA60/MA20 + 20% 波动目标）+ overlay。

## 当前状态（2026-12-02）
- trend_state = RANGE；flow_confirmation = CONFIRM（3/3）；distribution_risk = WATCH；recovery = NONE。
- wave：沪深300/上证回调中，创业板主升浪初期；不是全面上涨趋势。

## 结果

### V6 5 日 sleeve（2024-08~2026-07，464 日，15bp/边）
| 策略 | CAGR | MDD | Sharpe |
|---|---:|---:|---:|
| base | 33.86% | -26.87% | 1.14 |
| price_only | 12.41% | -22.30% | 0.74 |
| trend_flow | 12.28% | -22.71% | 0.72 |
| trend_flow_dist | 10.68% | -20.01% | 0.69 |
| dist_only | 30.45% | -24.38% | 1.09 |
| flow_dist_only | 30.20% | -24.73% | 1.10 |

### Swing 20 日 top20（2783 日，15bp/边）
| 策略 | CAGR | MDD | Sharpe |
|---|---:|---:|---:|
| base | 32.20% | -58.21% | 1.05 |
| price_only | 10.79% | -40.29% | 0.72 |
| dist_only | 29.58% | -56.99% | 1.02 |

### 纯沪深300趋势（2016-2026）
| 策略 | CAGR | MDD | Sharpe |
|---|---:|---:|---:|
| 买入持有 | +1.5% | — | — |
| MA 趋势 | -1.24% | -38.23% | -0.04 |
| MA+波动目标 | -1.09% | -36.16% | -0.04 |
| +flow | -1.86% | -37.57% | -0.11 |
| +distribution | -2.18% | -37.23% | -0.17 |

## 结论
- **趋势状态 overlay 降低了收益，风险调整后并未改善**：V6 从 33.9%→12.4%，Swing 32.2%→10.8%；MDD 改善但 Calmar/Sharpe 下降。
- **仅派发风险 overlay 接近中性**：V6 30.45%/-24.38%（ΔCAGR -3.42pp/ΔMDD +2.49pp），Swing 29.58%/-56.99%（略降）。
- **纯 MA 趋势基线本身在沪深300 2016-2026 是负收益**；这与探索发现一致：该系统/样本的 alpha 更偏反转，naive 趋势/动量不是正 edge。
- 资金/热度在趋势 overlay 上没有增量；不能据此改仓位。
- 下一步按 spec 做 episode/rule search（P/F/D/R 预注册规则），但首轮证据不支持“趋势 overlay 改善组合”的假设；若后续仍失败，应停止此方向，而不是继续调参。

## 代码
- `analysis/trend_state.py`（状态 + self-test）
- `backtest/trend_overlay_backtest.py`（V6 sleeve）
- `backtest/trend_swing_nav.py`（swing 20 日 NAV）
- `backtest/trend_index_overlay.py`（纯趋势基线）
- `docs/trend-overlay-spec-20261203.md`（冻结定义/规则/验收）
