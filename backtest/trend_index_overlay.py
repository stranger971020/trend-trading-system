#!/usr/bin/env python3
"""trend_index_overlay.py — 纯趋势基线（沪深300）+ 资金/热度 overlay

2026-12-03。回答“趋势交易”而不是 swing 反转：
  T0 买入持有
  T1 MA 趋势：close>MA60 且 MA20>MA60 → 1；close>MA20 → 0.5；else 0
  T2 T1 + 20% 波动目标
  T3 T2 + flow CONFIRM/DIVERGE（仅 ±0.1）
  T4 T3 + distribution HIGH/WATCH（减 0.2/0.1）
成本 15bp/边；2016-2026 全样本，粗分训练/测试。
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from analysis.trend_state import build_history  # noqa: E402

COST = 0.0015


def load_index():
    import sqlite3
    import config
    c = sqlite3.connect(config.DB_PATH)
    d = pd.read_sql_query(
        "SELECT trade_date, close FROM sw_index_daily WHERE ts_code='000300.SH' "
        "AND trade_date>='20160101' ORDER BY trade_date", c)
    c.close()
    d["ma20"] = d.close.rolling(20).mean()
    d["ma60"] = d.close.rolling(60).mean()
    d["rv20"] = d.close.pct_change().rolling(20).std() * np.sqrt(252)
    return d.reset_index(drop=True)


def simulate(df, states, policy):
    nav = [1.0]; prev = 0.0
    for i in range(1, len(df)):
        r = df.close.iloc[i] / df.close.iloc[i - 1] - 1
        row = df.iloc[i - 1]
        if row.close > row.ma60 and row.ma20 > row.ma60:
            base = 1.0
        elif row.close > row.ma20:
            base = 0.5
        else:
            base = 0.0
        if policy in ("T2", "T3", "T4") and row.rv20 > 0:
            base *= min(1.0, 0.20 / row.rv20)
        if policy in ("T3", "T4"):
            s = states.get(row.trade_date, {})
            f = s.get("flow_confirmation")
            base += 0.1 if f == "CONFIRM" else (-0.1 if f == "DIVERGE" else 0)
            if policy == "T4":
                d = s.get("distribution_risk")
                base -= 0.2 if d == "HIGH" else (0.1 if d == "WATCH" else 0)
        base = float(np.clip(base, 0, 1))
        r = r * base - abs(base - prev) * COST
        nav.append(nav[-1] * (1 + r)); prev = base
    return np.array(nav[1:])


def metrics(nav):
    rets = nav[1:] / nav[:-1] - 1; years = len(rets) / 252
    return {"cagr": nav[-1] ** (1 / years) - 1, "mdd": float((nav / np.maximum.accumulate(nav) - 1).min()),
            "sharpe": rets.mean() / rets.std() * np.sqrt(252) if rets.std() else np.nan}


def main():
    df = load_index()
    st = build_history("20160101", "20261202")
    states = {r.trade_date: r._asdict() for r in st.itertuples()}
    print(f"{len(df)} 日 · {df.trade_date.min()}~{df.trade_date.max()}")
    bh = df.close.iloc[-1] / df.close.iloc[0] - 1
    print(f"T0 买入持有 累计 {bh*100:+.1f}% / 年化 {((1+bh)**(252/len(df))-1)*100:+.1f}%")
    for pol in ("T1", "T2", "T3", "T4"):
        m = metrics(simulate(df, states, pol))
        print(f"{pol} CAGR {m['cagr']*100:7.2f}% MDD {m['mdd']*100:7.2f}% Sharpe {m['sharpe']:5.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
