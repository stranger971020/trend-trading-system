# 趋势交易 Overlay Spec（冻结版，2026-12-03）

> 先冻结定义/规则/验收门槛，再看 OOS；避免事后调参。

## 1. 目标
趋势交易增强，不预测顶/底。价格趋势是主开关；两融/ETF/主力流/热度只做确认、派发风险、恢复确认。

## 2. 状态
- `trend_state`: UP_STRONG / UP_EARLY / RANGE / DOWN / PANIC
  - 价格分 0-4：close>MA20、MA20>MA60、MA60>MA200、MA20 5日斜率>0；ADX/ret20/dd250。
  - PANIC：limit_down>=25 或 (breadth<=0.20 且 dd250<=-0.12)。
- `flow_confirmation`: CONFIRM(≥2)/MIXED(1)/DIVERGE(0)，三票=两融5日、ETF5日、主力5日。
- `distribution_risk`: HIGH(≥2)/WATCH(1)/NONE，三项=heat/margin拥挤、广度<70、ETF5<30或main5<0。
- `recovery_state`: CAPITULATION/STABILIZING/RECLAIMED/NONE。
- 连续 2 日确认；PANIC 当日；曝光日变动≤20%；减仓 3 日。

## 3. 规则库（预注册）
P1 MA 结构（<MA20×0.7/<MA60×0.5/<MA200×0.2；收回 2 日恢复）
P2 MA 斜率 risk-on/off
P3 波动目标 clip(20%/rv20,0,1)
P4 60日高点回撤>8%减1/3、>12%再减1/3
F1 三路全负→禁加仓/收紧trailing
F2 UP+≥2路正→满 exposure，否则≤0.7
F3 margin z>1.5 且 price_ext>90→WATCH；广度收窄才 trim20%
F4 panic后两融/ETF转正3/5日→加1/3
D1 heat≥80+breadth<70+etf5<30 → 3日减30%，heat<65/breadth>55%恢复
D2 limit_down≥25 不杀跌、禁新仓，等 STABILIZING
D3 用户示例（-2%+down80%+跌停/涨停≥3）→ distribution HIGH 5日、收紧止损，不作顶预测
D4 breadth 5日<-15pp 且指数涨 → WATCH 禁加
R1 panic后 breadth 5日+15pp 且 close>MA20 → 分批再入
R2 两融5>0 且 ETF5>0 → 确认恢复
R3 close>MA20>MA60 且 MA20 斜率>0 → 满 exposure
R4 再创新低/breadth<25% → 回 PANIC

## 4. 验收（全部满足才进影子）
1. OOS Calmar +0.10，至少 2/3 折
2. MDD 改善≥3pp 且 CAGR 让渡≤2pp，或 CAGR 改善且 MDD 不恶化
3. 上涨捕获≥85%，假退出≤40%
4. 25bp/边成本后仍有效
5. OOS ≥8 risk-off episode、≥5 recovery episode
6. 资金/热度必须优于 price-only（至少一个主指标）
7. leave-one-episode-out 仍正
8. 影子≥3个月、≥10信号、用户同意后才改仓位

## 5. 基线
- 主：swing 20日 top20（2021/2023-24/2025-26，0.15%/边）
- 次：V6 5日 sleeve（2024-08~2026-07）
- 长历史：V6 walk-forward 2016+ 可选，约 8-15h，不阻塞。

## 6. 数据 as-of
两融 T+1、ETF 份额 T+1、主力流收盘后、heat margin 分量次日 08:05 才齐；过期降级，不静默使用。
