#!/usr/bin/env python3
"""margin_crowding.py — 两融 × ETF × 主力流 同向流入观察（P3 探索）

2026-12-03。P3 完整样本（2015-2026）结论：
  · 两融↑ + ETF申购↑：未来20日 -0.30%（基准 +0.28%），回撤≥10% 7%；
  · 三路同向流入（两融/ETF/主力流都为正）：仅 23 天，回撤≥10% 17%；
  · 两融↓ + ETF申购：+0.54%，但分年不稳定，不能单独抄底。
2026-12-03 用户审计后降级：这是「资金同向流入」的观察，不是仓位拥挤度；
样本仅 23 天/11 段、事后选阈值、未做样本外验证。只做风险提示，不做买卖信号。
"""
from __future__ import annotations

import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from analysis.margin_market_store import load_market  # noqa: E402


def compute(asof: str | None = None) -> dict:
    from analysis.margin_flow_crosscheck import etf_netbuy, mainflow_df
    m = load_market()
    m["total"] = (m.rzye + m.rqye) / 1e8
    m["chg5"] = m.total.pct_change(5) * 100
    if asof:
        m = m[m.trade_date <= str(asof)]
    e = etf_netbuy()
    e["etf5"] = e.etf_netbuy_yi.rolling(5).sum()
    if asof:
        e = e[e.trade_date <= str(asof)]
    mf = mainflow_df()
    if asof:
        mf = mf[mf.trade_date <= str(asof)]
    m = m.dropna(subset=["chg5"])
    e = e.dropna(subset=["etf5"])
    mf = mf.dropna(subset=["main5"])
    if m.empty or e.empty:
        return {"status": "数据不足", "watch": False,
                "note": "两融或 ETF 数据不足"}
    mr = m.iloc[-1]
    er = e.iloc[-1]
    fr = mf.iloc[-1] if not mf.empty else None
    m5, e5 = float(mr.chg5), float(er.etf5)
    f5 = float(fr.main5) if fr is not None else None
    up_m, up_e = m5 > 0, e5 > 0
    up_f = (f5 is not None and f5 > 0)
    if up_m and up_e and up_f:
        status = "三路同向流入（观察）"
        note = "观察：全样本23天/11段；样本外2022-26 n=10、20日 -3.23%、回撤30%，方向不稳，仅观察"
        watch = True
    elif up_m and up_e:
        status = "两融+ETF同向申购（观察）"
        note = "观察：全样本574天；样本外2022-26 20日 -0.72%（基准 -0.17%），仅弱提示"
        watch = True
    elif (not up_m) and up_e and up_f:
        status = "去杠杆+机构托底"
        note = "历史20日 +0.54%，但分年不稳定，不能单独抄底"
        watch = False
    elif (not up_m) and (not up_e) and (f5 is not None and f5 <= 0):
        status = "三路同向流出"
        note = "历史方向不稳定（2015/2018 继续跌，2020/2023 接近底部）"
        watch = False
    else:
        status = "分歧"
        note = "三路资金方向不一致，无稳定统计优势"
        watch = False
    return {
        "asof_margin": mr.trade_date, "asof_etf": er.trade_date,
        "asof_main": fr.trade_date if fr is not None else None,
        "margin5": round(m5, 2), "etf5_yi": round(e5, 1),
        "main5_yi": round(f5, 1) if f5 is not None else None,
        "status": status, "watch": watch, "note": note,
    }


if __name__ == "__main__":
    import json
    print(json.dumps(compute(), ensure_ascii=False, indent=1))
