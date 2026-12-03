#!/usr/bin/env python3
"""
national_team.py — 平准基金(国家队)进出场信号引擎（分析层）

三层信号 + 交叉验证矩阵（方案见 raw/articles/平准基金追踪方案_20261106.md）:
  L1 ETF份额净申赎   (日频, etf_share 表 — 核心抓手)
  L2 指数点位语境     (sw_index_daily 表 — 复用v6已有数据, 不取数)
  L3 融资余额方向     (margin_cache 表 — 复用v6已有数据, 不取数)

判定矩阵:
  离场(Exit):    核心池≥3只连续净赎回 + 无科技ETF对冲申购 + 点位弱势/杠杆降
  入场(Entry):   核心池多只大额净申购 + 点位低位 + 杠杆升
  调仓(Rotate):  宽基赎 + 行业/主题ETF等量申 → 内部挪腾, 非离场
  中性(Neutral): 信号不足或互相矛盾

用法:
  python3 analysis/national_team.py                 # 最新交易日卡片
  python3 analysis/national_team.py --date 20261105 # 指定日期
  python3 analysis/national_team.py --json          # JSON输出(供v6报告层调用)

── Changelog ──
# 2026-12-02 Claude: 日期一致性 — 国家队日报只用「全池 11 只共同数据日」；
#   max(trade_date) 可能是部分池（沪市 T+1 未发布），原逻辑会产出混合日期报告。
#   新增 partial_latest 字段记录被回退的最新日，asof_date 用共同日。
# 2026-11-06 Hermes: Claude黑盒审计后修复(F-01..F-07) —
#   · 幅度门槛: 连续N日累计变动≥份额1%(MATERIAL_PCT)才算"大幅"; 原只看天数→噪声级流动也判high
#     (实测8月真离场: 中证1000 5日-36%, 但同期高波动使z仅-2.3 → 用z做门槛会漏真信号, 故用%)
#   · 2日早期预警路径现在同样执行调仓排除(原只统计streak>=3 → 有行业对冲仍判EXIT)
#   · 核心池内部多空相抵(|净额|<30%总额)判中性(原4进4出被判high EXIT)
#   · 广度<50%时 high→medium; 缺as-of价格时stderr显式告警(不再静默用1.0)
#   · 金额窗口与streak窗口统一(w=最长连续天数, 2..5)
# 2026-11-06 Hermes: 审计修复 —
#   · 份额单位统一为万份(回填akshare=份 / tushare=万份, 原差1e4倍→会造成假赎回)
#   · _load_etf_flow 补 asof_date 过滤(原指定历史日期会读未来数据); 非交易日回落最近数据日
#   · ROTATE 判定改为金额口径(行业申购金额/宽基赎回金额≥REBALANCE_RATIO); 原常量从未生效,
#     一只小ETF 3连申购即可把系统性赎回降级为"调仓"
#   · 置信度接入点位/杠杆交叉验证; 剔除>10x量级跳变点
# 2026-11-06 Hermes: 初版。阈值基于核心池真实份额波动校准(见方案文档)。
─────────────
"""

import argparse
import json
import os
import sqlite3
import sys
from datetime import datetime

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, PROJECT_ROOT)

import config  # noqa: E402

DB_PATH = config.DB_PATH

CORE_POOL = [
    ("510300.SH", "华泰柏瑞沪深300ETF"),
    ("510310.SH", "易方达沪深300ETF"),
    ("510330.SH", "华夏沪深300ETF"),
    ("159919.SZ", "嘉实沪深300ETF"),
    ("510050.SH", "华夏上证50ETF"),
    ("510500.SH", "南方中证500ETF"),
    ("512100.SH", "南方中证1000ETF"),
    ("159845.SZ", "华夏中证1000ETF"),
]
SECTOR_POOL = [
    ("588000.SH", "科创50ETF"),
    ("159915.SZ", "创业板ETF"),
    ("512480.SH", "半导体ETF"),
]

# ── 信号阈值（基于真实数据校准, 见方案文档 §五）──
STREAK_DAYS = 3            # 连续净申赎天数触发线
MIN_CORE_HIT = 3           # 核心池至少N只同向才构成"系统性"信号
ZSCORE_THR = 2.0           # 单日变动 > 自身20日基线2σ → 异常放大
REBALANCE_RATIO = 0.5      # 行业ETF申购 ≥ 宽基赎回的50% → 判定调仓而非离场
MATERIAL_PCT = 1.0         # 连续N日累计变动 ≥ 份额的1.0% → 才算"大幅"(2026-11-06审计校准)
MIXED_RATIO = 0.3          # 核心池内部多空相抵: |净额| < 30%×总额 → 内部对倒(非系统性离场)


def _load_etf_flow(conn, asof_date: str, lookback=30):
    """核心池+行业池份额序列 → {code: [(date, share_wan), ...]} (旧→新)

    2026-11-06 Hermes 审计修复:
      · 原版漏 asof_date 过滤 → 指定历史日期时读到未来数据(look-ahead)
      · 加入量级跳变过滤 → 单位/折算导致的 >10x 突变不污染 z-score 与连续判定
    """
    codes = [c for c, _ in CORE_POOL + SECTOR_POOL]
    out = {}
    for code in codes:
        rows = conn.execute(
            "SELECT trade_date, fd_share FROM etf_share WHERE ts_code=? AND trade_date<=? "
            "ORDER BY trade_date DESC LIMIT ?", (code, asof_date, lookback)
        ).fetchall()
        if len(rows) >= 3:
            pairs = _drop_scale_jumps([(d, s) for d, s in reversed(rows)])
            if len(pairs) >= 3:
                out[code] = pairs
    return out


def _drop_scale_jumps(pairs):
    """剔除数量级跳变(>10x或<0.1x)的异常点 — 防止单位错误/份额折算造成假信号。"""
    if not pairs:
        return pairs
    out = [pairs[0]]
    for d, s in pairs[1:]:
        prev = out[-1][1]
        if prev and prev > 0 and s and s > 0:
            ratio = s / prev
            if ratio > 10 or ratio < 0.1:
                print(f"⚠️ 份额量级异常已剔除 {d}: {prev:.0f}→{s:.0f} (×{ratio:.4f})", file=sys.stderr)
                continue
        out.append((d, s))
    return out


def _zscore_series(pairs):
    """份额序列 → 逐日 z-score (相对前20日均值/标准差)。返回与 pairs 对齐的列表。"""
    import statistics
    shares = [s for _, s in pairs]
    deltas = [shares[i] - shares[i - 1] for i in range(1, len(shares))]
    zs = [None]
    for i, d in enumerate(deltas):
        window = deltas[max(0, i - 20):i] or deltas[:max(1, i)]
        if len(window) < 5:
            zs.append(None)
            continue
        mu = statistics.fmean(window)
        sd = statistics.pstdev(window) or 1e-9
        zs.append((d - mu) / sd)
    return zs


def _cum_pct(pairs, k):
    """k日累计变动占期初份额的百分比 — "大幅"的尺度无关口径。

    2026-11-06 Claude黑盒审计后校准: z 口径在"高波动期的大额离场"上会失效
    (实测8月某段: 中证1000份额5日-36%、华泰柏瑞300 11日-16%, 但 cum_z 仅 -2.3/-1.7),
    因此幅度门槛改为份额相对变动%%。k 取该ETF自身连续天数(上限20)。
    """
    shares = [s for _, s in pairs]
    if len(shares) <= k or shares[-1 - k] == 0:
        return 0.0
    return (shares[-1] / shares[-1 - k] - 1) * 100


def _consecutive_streak(pairs, direction: str):
    """从最新日往回数连续同向天数 (direction='in'申购/'out'赎回)。"""
    shares = [s for _, s in pairs]
    streak = 0
    for i in range(len(shares) - 1, 0, -1):
        d = shares[i] - shares[i - 1]
        if (direction == "in" and d > 0) or (direction == "out" and d < 0):
            streak += 1
        else:
            break
    return streak


def _index_context(conn, asof_date: str):
    """沪深300点位语境(复用 sw_index_daily, 不取数)。"""
    rows = conn.execute(
        "SELECT trade_date, close FROM sw_index_daily WHERE ts_code='000300.SH' "
        "AND trade_date<=? ORDER BY trade_date DESC LIMIT 61", (asof_date,)
    ).fetchall()
    if len(rows) < 21:
        return None
    closes = [c for _, c in reversed(rows)]
    cur, low60, high60 = closes[-1], min(closes), max(closes)
    pos_in_range = (cur - low60) / (high60 - low60 + 1e-9) * 100
    return {
        "close": round(cur, 2),
        "pos_in_60d_range_pct": round(pos_in_range, 1),   # 0=贴60日低点, 100=高点
        "chg_5d_pct": round((closes[-1] / closes[-6] - 1) * 100, 2) if len(closes) >= 6 else None,
    }


def _margin_context(conn, asof_date: str):
    """全市场两融趋势（复用 margin_cache，不取数）。

    2026-12-03 修复：只用「覆盖 >=4000 只」的完整日，避免 11-20 这类半截数据
    把 5 日变化算成 +95%；同时给出融资/融券/两融合计与 asof_date。
    """
    # 2026-12-03: 统一走交易所汇总（margin_market.csv），避免逐股聚合口径
    try:
        from analysis.margin_market_store import load_market
        md = load_market()
        md = md[md["trade_date"] <= str(asof_date)].tail(260)
        rows = [(r.trade_date, r.rzye, r.rqye, 1) for r in md.itertuples()]
    except Exception:  # noqa: BLE001
        rows = None
    if not rows:
        rows = conn.execute(
            "SELECT trade_date, SUM(rzye), SUM(COALESCE(rqye, 0)), COUNT(*) "
            "FROM margin_cache WHERE trade_date<=? "
            "GROUP BY trade_date HAVING COUNT(*)>=4000 "
            "ORDER BY trade_date DESC LIMIT 260", (asof_date,)
        ).fetchall()
        rows = list(reversed(rows))
    if len(rows) < 6:
        return None
    rz = [r[1] for r in rows]
    rq = [r[2] for r in rows]
    tot = [a + b for a, b in zip(rz, rq)]
    chg_5d = (tot[-1] / tot[-6] - 1) * 100
    chg_5d_total = chg_5d
    # 5 日变化的 z-score（用前 60 个同日距变化做基线）→ 杠杆加速/去化
    hist = [(tot[i] / tot[i - 5] - 1) * 100 for i in range(5, len(tot) - 1)]
    win = hist[-120:] if len(hist) >= 120 else hist
    z = None
    if len(win) >= 20:
        mu = sum(win) / len(win)
        sd = (sum((x - mu) ** 2 for x in win) / len(win)) ** 0.5
        if sd:
            z = round((chg_5d - mu) / sd, 2)
    pct = None
    if len(tot) >= 20:
        base = tot[-61:-1] if len(tot) >= 61 else tot[:-1]
        if base:
            pct = round(sum(1 for x in base if x <= tot[-1]) / len(base) * 100, 0)
    pct250 = None
    if len(tot) >= 120:
        b250 = tot[-251:-1] if len(tot) >= 251 else tot[:-1]
        if b250:
            pct250 = round(sum(1 for x in b250 if x <= tot[-1]) / len(b250) * 100, 0)
    regime = ("杠杆加速" if (z is not None and z >= 2)
              else ("去杠杆压力" if (z is not None and z <= -2) else "平稳"))
    if pct250 is not None and pct250 <= 10 and z is not None and z >= 2:
        level_state = "低位快速再杠杆"
        warning = "低位快速再杠杆：中期低位、短期加速（20日偏多/短期回撤风险需观察）"
    elif pct250 is not None and pct250 <= 10:
        level_state, warning = "低位（过冷）", "过冷：未来20日反弹概率高于基准"
    elif z is not None and z >= 2:
        level_state, warning = "加速（观察）", "加速（观察）：短期回撤风险需观察"
    elif z is not None and z <= -2:
        level_state, warning = "快速去杠杆", "去杠杆：波动放大"
    elif pct250 is not None and pct250 >= 90:
        level_state, warning = "高位", "高位：不单独预示下跌"
    else:
        level_state, warning = "中性", "正常"
    return {
        "asof_date": rows[-1][0],
        "rzye_latest_yi": round(rz[-1] / 1e8, 0),          # 融资余额（元→亿）
        "rqye_latest_yi": round(rq[-1] / 1e8, 0),          # 融券余额
        "rzrqye_latest_yi": round(tot[-1] / 1e8, 0),       # 两融合计
        "chg_5d_pct": round(chg_5d, 2),                    # 两融合计 5 日变化
        "chg_5d_pct_total": round(chg_5d_total, 2),
        "chg_5d_z": z,
        "pct_60d": pct,
        "pct_250d": pct250,
        "leverage_regime": regime,
        "level_state": level_state,
        "extreme_warning": warning,
    }


def _latest_close(conn, code, asof_date=None):
    """ETF收盘价(≤asof_date, 审计修复: 原版取全表最新→历史回测会用到未来价格)。"""
    if asof_date:
        row = conn.execute(
            "SELECT close FROM etf_daily WHERE ts_code=? AND trade_date<=? "
            "ORDER BY trade_date DESC LIMIT 1", (code, asof_date)).fetchone()
    else:
        row = conn.execute(
            "SELECT close FROM etf_daily WHERE ts_code=? ORDER BY trade_date DESC LIMIT 1",
            (code,)).fetchone()
    return row[0] if row else None


def _cum_amount(pairs, n, price):
    """近n日净申赎金额(万元) = 份额变动(万份) × 价格(元)。"""
    shares = [s for _, s in pairs]
    if len(shares) <= n:
        return 0.0
    return (shares[-1] - shares[-1 - n]) * (price or 1.0)


def compute_national_team(asof_date: str = None):
    """主信号函数。返回 dict(供卡片渲染/JSON/v6报告层复用)。"""
    conn = sqlite3.connect(DB_PATH)
    try:
        asof_date = asof_date or conn.execute(
            "SELECT max(trade_date) FROM etf_share").fetchone()[0]
        if not asof_date:
            return {"verdict": "NO_DATA", "detail": "etf_share 表为空, 先跑 national_team_updater.py"}
        # 指定日期可能非交易日/无数据 → 回落到该日之前最近的真实数据日(避免标签与数据不符)
        actual = conn.execute(
            "SELECT max(trade_date) FROM etf_share WHERE trade_date<=?", (asof_date,)).fetchone()[0]
        if not actual:
            return {"verdict": "NO_DATA", "detail": f"{asof_date} 之前无ETF份额数据"}
        # 2026-12-02: 日期一致性 — 只用「全池共同数据日」，避免沪/深一侧未发布时
        # 用 max(trade_date)=D 但部分 ETF 仍是 D-1，产出混合日期报告。
        all_codes = [c for c, _ in CORE_POOL + SECTOR_POOL]
        ph = ",".join("?" * len(all_codes))
        _common = conn.execute(
            f"SELECT trade_date FROM etf_share WHERE ts_code IN ({ph}) AND trade_date<=? "
            "GROUP BY trade_date HAVING COUNT(DISTINCT ts_code)=? "
            "ORDER BY trade_date DESC LIMIT 1",
            (*all_codes, actual, len(all_codes))).fetchone()
        common = _common[0] if _common else actual
        partial_latest = actual if common != actual else None
        if partial_latest:
            print(f"⚠️ etf_share 最新日 {actual} 非全池完整；国家队日报回退到共同日 {common}",
                  file=sys.stderr)
        asof_date = common

        flow = _load_etf_flow(conn, asof_date)
        core_codes = [c for c, _ in CORE_POOL]
        sector_codes = [c for c, _ in SECTOR_POOL]

        # ── L1: ETF份额信号 ──
        per_etf = {}
        for code in core_codes + sector_codes:
            if code not in flow:
                continue
            pairs = flow[code]
            zs = _zscore_series(pairs)
            last_z = next((z for z in reversed(zs) if z is not None), 0.0)
            s_in = _consecutive_streak(pairs, "in")
            s_out = _consecutive_streak(pairs, "out")
            k_pct = max(3, min(max(s_in, s_out), 20))   # 幅度窗口 = 该ETF自身连续天数
            per_etf[code] = {
                "name": dict(CORE_POOL + SECTOR_POOL)[code],
                "streak_in": s_in,
                "streak_out": s_out,
                "last_zscore": round(last_z, 2),
                "pct_move": round(_cum_pct(pairs, k_pct), 2),   # 近k日累计变动%
                "pct_window": k_pct,
            }

        core = {c: v for c, v in per_etf.items() if c in core_codes}
        sector = {c: v for c, v in per_etf.items() if c in sector_codes}

        # 系统性方向判定（核心池≥MIN_CORE_HIT只同向, 且幅度显著）
        # 2026-11-06 审计修复(Claude黑盒审计 F-01/F-06):
        #   原逻辑只看"连续天数"不看幅度 → 噪声级连续小额流动也判 high EXIT。
        #   幅度门槛用"份额相对变动%%"(尺度无关): 实测8月真离场段中证1000 5日-36%%,
        #   而同期日波动极大导致 z 仅-2.3 — 用 z 做门槛会滤掉真信号。
        n_in = sum(1 for v in core.values()
                   if v["streak_in"] >= STREAK_DAYS and v["pct_move"] >= MATERIAL_PCT)
        n_out = sum(1 for v in core.values()
                    if v["streak_out"] >= STREAK_DAYS and v["pct_move"] <= -MATERIAL_PCT)
        # 早期预警(≥2日): 同样要过幅度门槛
        n_out2 = sum(1 for v in core.values()
                     if v["streak_out"] >= 2 and v["pct_move"] <= -MATERIAL_PCT)
        big_surge_in = sum(1 for v in core.values() if v["last_zscore"] > ZSCORE_THR and v["streak_in"] >= 2)
        big_drop = sum(1 for v in core.values() if v["last_zscore"] < -ZSCORE_THR and v["streak_out"] >= 2)

        # 调仓排除(金额口径, 2026-11-06 Hermes 审计修复; Claude审计 F-02/F-07 再修):
        #   · 按金额(份额×价格)比较, 不看"有没有申购"
        #   · 金额窗口与前缀天数统一: w = 触发ETF里最长的连续天数(2..5)
        #   · 早期预警路径(2日)也必须执行调仓排除 — 原版只统计streak>=3, 导致2日路径漏检
        _streaks = [v["streak_out"] for v in core.values() if v["streak_out"] >= 2] + \
                   [v["streak_in"] for v in core.values() if v["streak_in"] >= 2]
        w = max(2, min(max(_streaks) if _streaks else STREAK_DAYS, 5))
        prices = {c: _latest_close(conn, c, asof_date) for c in core_codes + sector_codes}
        missing_prices = [c for c in core_codes + sector_codes if prices.get(c) is None]
        if missing_prices:
            print(f"⚠️ 缺as-of价格, 金额按1.0兜底(金额比较退化): {missing_prices[:4]}", file=sys.stderr)

        _core_amts = {c: _cum_amount(flow[c], w, prices.get(c)) for c in core if c in flow}
        net_core_amt = sum(_core_amts.values())                     # 有符号净额
        gross_core_amt = sum(abs(x) for x in _core_amts.values())   # 总变动额
        mixed_internal = gross_core_amt > 0 and abs(net_core_amt) < MIXED_RATIO * gross_core_amt

        core_out_amt = sum(-x for c, x in _core_amts.items()
                           if x < 0 and core[c]["streak_out"] >= 2)
        sector_in_amt = sum(
            _cum_amount(flow[c], w, prices.get(c))
            for c, v in sector.items()
            if v["streak_in"] >= 2 and _cum_amount(flow[c], w, prices.get(c)) > 0
        )
        rotate_flag = core_out_amt > 0 and sector_in_amt >= REBALANCE_RATIO * core_out_amt

        l1_verdict = "neutral"
        if mixed_internal:
            l1_verdict = "neutral"     # 核心池内部多空相抵 → 不是系统性方向(Claude审计 F-03)
        elif n_out >= MIN_CORE_HIT or (big_drop >= 2 and n_out2 >= 2):
            l1_verdict = "exit"        # 宽基赎+行业申 → 下方矩阵自动降级为 ROTATE
        elif n_in >= MIN_CORE_HIT or big_surge_in >= 3:
            l1_verdict = "entry"

        # ── L2/L3: 语境信号（复用v6已有表）──
        idx_ctx = _index_context(conn, asof_date)
        margin_ctx = _margin_context(conn, asof_date)

        # ── 交叉验证矩阵 → 最终判定 ──
        pos = (idx_ctx or {}).get("pos_in_60d_range_pct")
        m_chg = (margin_ctx or {}).get("chg_5d_pct")

        if l1_verdict == "exit":
            verdict, confidence = "EXIT", "high"
            if rotate_flag:
                verdict, confidence = "ROTATE", "medium"   # 行业申购金额对冲宽基赎回 = 调仓
            elif pos is not None and pos > 70:
                confidence = "low"                        # 点位高位 → 可能是获利了结而非撤退
            elif m_chg is not None and m_chg > 1.5:
                confidence = "medium"                     # 杠杆反升 → 与"系统性撤退"矛盾, 打折
        elif l1_verdict == "entry":
            verdict, confidence = "ENTRY", "high"
            if m_chg is not None and m_chg < -1.5:
                confidence = "medium"   # 杠杆在降 → 入场信号打折
            if pos is not None and pos > 70:
                confidence = "low" if confidence == "medium" else "medium"  # 点位不低 → 可能是散户/机构申购而非托市
        else:
            verdict, confidence = "NEUTRAL", "-"

        # 广度折扣(Claude审计 F-04): 只有少数核心ETF参与时, high 置信度过高。
        # 用触发该信号的计数器(早期预警走 n_out2 / big_surge_in), 避免广度被误算。
        if l1_verdict == "exit":
            _active = max(n_out, n_out2)
        elif l1_verdict == "entry":
            _active = max(n_in, big_surge_in)
        else:
            _active = 0
        breadth = _active / len(core) if core else 0.0
        if verdict in ("ENTRY", "EXIT") and breadth < 0.5 and confidence == "high":
            confidence = "medium"

        return {
            "asof_date": asof_date,
            "partial_latest": partial_latest,
            "verdict": verdict,
            "confidence": confidence,
            "l1_etf_flow": {
                "core": core, "sector": sector, "direction": l1_verdict,
                "rotate_check": {
                    "core_out_amt_wan": round(core_out_amt, 1),
                    "sector_in_amt_wan": round(sector_in_amt, 1),
                    "ratio": round(sector_in_amt / core_out_amt, 3) if core_out_amt > 0 else None,
                    "threshold": REBALANCE_RATIO,
                    "window_days": w,
                    "net_core_amt_wan": round(net_core_amt, 1),
                    "gross_core_amt_wan": round(gross_core_amt, 1),
                    "mixed_internal": mixed_internal,
                    "prices_missing": missing_prices,
                },
            },
            "l2_index_context": idx_ctx,
            "l3_margin_context": margin_ctx,
        }
    finally:
        conn.close()


def render_card(result: dict) -> str:
    """人类可读卡片（Telegram/终端通用）。"""
    if result.get("verdict") == "NO_DATA":
        return f"🏛️ 国家队雷达 | {result['detail']}"

    v = result["verdict"]
    icon = {"EXIT": "🔴", "ENTRY": "🟢", "ROTATE": "🔄", "NEUTRAL": "⚪"}[v]
    label = {"EXIT": "离场信号", "ENTRY": "入场信号", "ROTATE": "调仓换股(非离场)", "NEUTRAL": "中性/无明确信号"}[v]

    lines = [f"🏛️ 国家队雷达 | {result['asof_date']} | {icon} {label}",
             f"置信度: {result['confidence']}", ""]

    core = result["l1_etf_flow"]["core"]
    hits_in = [(v2["name"], v2["streak_in"]) for v2 in core.values()
               if v2["streak_in"] >= STREAK_DAYS and v2.get("pct_move", 0) >= MATERIAL_PCT]
    hits_out = [(v2["name"], v2["streak_out"]) for v2 in core.values()
                if v2["streak_out"] >= STREAK_DAYS and v2.get("pct_move", 0) <= -MATERIAL_PCT]
    surges = [(v2["name"], v2["last_zscore"]) for v2 in core.values() if abs(v2["last_zscore"]) > ZSCORE_THR]

    lines.append(f"▸ 核心池连续申购≥{STREAK_DAYS}日: {len(hits_in)}只 " +
                 (f"({', '.join(n for n, _ in hits_in[:4])})" if hits_in else ""))
    lines.append(f"▸ 核心池连续赎回≥{STREAK_DAYS}日: {len(hits_out)}只 " +
                 (f"({', '.join(n for n, _ in hits_out[:4])})" if hits_out else ""))
    if surges:
        lines.append("▸ 单日异常放大(>2σ): " + ", ".join(f"{n} {z:+.1f}σ" for n, z in surges[:5]))

    sector = result["l1_etf_flow"]["sector"]
    sec_in = [(v2["name"], v2["streak_in"]) for v2 in sector.values() if v2["streak_in"] >= 2]
    if sec_in:
        _rc = result["l1_etf_flow"].get("rotate_check") or {}
        _tag = ""
        if _rc.get("core_out_amt_wan"):
            _tag = (f" → 调仓特征(行业申购/宽基赎回={(_rc.get('ratio') or 0)*100:.0f}%,"
                    f" 阈值{_rc.get('threshold', 0.5)*100:.0f}%)")
        lines.append(f"▸ 行业ETF申购≥{STREAK_DAYS}日: {', '.join(n for n, _ in sec_in)}{_tag}")

    idx = result.get("l2_index_context") or {}
    if idx:
        pos = idx.get("pos_in_60d_range_pct")
        zone = "低位区" if pos < 30 else ("中位区" if pos < 70 else "高位区")
        lines.append(f"▸ 沪深300 {idx['close']} | 60日区间{pos:.0f}%({zone}) | 5日{idx.get('chg_5d_pct', 'N/A')}%")

    mg = result.get("l3_margin_context") or {}
    if mg:
        chg = mg.get("chg_5d_pct_total", mg.get("chg_5d_pct"))
        trend = "升" if chg > 0.5 else ("降" if chg < -0.5 else "平")
        lines.append(
            f"▸ 两融余额 {mg.get('rzrqye_latest_yi', mg['rzye_latest_yi']):.0f}亿"
            f"（融资{mg['rzye_latest_yi']:.0f}+融券{mg.get('rqye_latest_yi', 0):.0f}）"
            f" | 5日{trend}({chg:+.2f}%)"
            f" | {mg.get('level_state', mg.get('leverage_regime', '—'))}"
            f"(z={mg.get('chg_5d_z', '—')}, 250日分位{mg.get('pct_250d', '—')}%)"
            f" | asof {mg.get('asof_date', '—')}")

    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", help="指定交易日 YYYYMMDD (默认最新)")
    ap.add_argument("--db", help="指定数据库路径(默认 config.DB_PATH; 黑盒测试用)")
    ap.add_argument("--json", action="store_true", help="JSON输出")
    args = ap.parse_args()

    if args.db:
        global DB_PATH
        DB_PATH = args.db

    result = compute_national_team(args.date)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(render_card(result))


if __name__ == "__main__":
    main()
