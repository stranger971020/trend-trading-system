#!/usr/bin/env python3
"""margin_oos_validation.py — 两融极端/资金同向流入的样本外验证

2026-12-03。规则在看到全样本后确定，因此必须做时间外推验证：
  · 训练：2015-01-01 ~ 2021-12-31
  · 测试：2022-01-01 ~ 2026-11-30（不重新调阈值）
  · 同时报告「每 20 个交易日取 1 天」的非重叠样本，降低前向窗口重叠影响。

覆盖：
  A. P2 市场极端：余额250日分位≤10 / ≥90、5日变化 z≥2 / ≤-2
  B. P3 资金同向流入：三路同向流入、两融↑+ETF申购↑
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from analysis.margin_flow_crosscheck import etf_netbuy, mainflow_df  # noqa: E402
from analysis.margin_market_store import load_market  # noqa: E402


def build() -> pd.DataFrame:
    m = load_market()
    m["total"] = (m.rzye + m.rqye) / 1e8
    m["chg5"] = m.total.pct_change(5) * 100
    m["chg20"] = m.total.pct_change(20) * 100
    m["z5"] = (m.chg5 - m.chg5.rolling(120, min_periods=60).mean()) / \
              m.chg5.rolling(120, min_periods=60).std()
    m["pct250"] = m.total.rolling(250, min_periods=120).apply(
        lambda x: (x <= x[-1]).mean() * 100, raw=True)
    e = etf_netbuy()
    e["etf5"] = e.etf_netbuy_yi.rolling(5).sum()
    mf = mainflow_df()
    c = __import__("sqlite3").connect(
        __import__("config").DB_PATH)
    idx = pd.read_sql_query(
        "SELECT trade_date, close FROM sw_index_daily WHERE ts_code='000300.SH' "
        "ORDER BY trade_date", c)
    c.close()
    idx["fwd5"] = idx.close.shift(-5) / idx.close - 1
    idx["fwd20"] = idx.close.shift(-20) / idx.close - 1
    fmin = idx.close.shift(-19).rolling(20, min_periods=1).min()
    idx["dd20"] = fmin / idx.close - 1
    df = m.merge(e, on="trade_date", how="left").merge(
        mf, on="trade_date", how="left").merge(
        idx[["trade_date", "fwd5", "fwd20", "dd20"]], on="trade_date", how="left")
    return df


def episodes(dates) -> int:
    last, n = None, 0
    for d in dates:
        if last is None or (pd.to_datetime(d) - pd.to_datetime(last)).days > 20:
            n += 1
        last = d
    return n


def stats(df: pd.DataFrame, mask: pd.Series, label: str, nl: bool = False):
    d = df[mask].copy()
    if nl:
        d = d.iloc[::20]
    d = d.dropna(subset=["fwd20"])
    if len(d) < 3:
        return
    print(f"{label:22} n={len(d):4d} 段={episodes(d.trade_date):2d} · "
          f"20日 {d.fwd20.mean()*100:+.2f}% · "
          f"P(涨≥10%) {(d.fwd20>=.10).mean():.0%} · "
          f"P(回撤≥10%) {(d.dd20<=-.10).mean():.0%}")


def main() -> int:
    df = build()
    for period, a, b in (("训练 2015-2021", "20150101", "20211231"),
                         ("测试 2022-2026", "20220101", "20261130")):
        d = df[(df.trade_date >= a) & (df.trade_date <= b)]
        print(f"\n===== {period}（{d.trade_date.min()}~{d.trade_date.max()}）")
        stats(d, pd.Series(True, index=d.index), "全样本")
        stats(d, d.pct250 <= 10, "P2: 余额分位≤10")
        stats(d, d.pct250 >= 90, "P2: 余额分位≥90")
        stats(d, d.z5 >= 2, "P2: 5日 z≥2")
        stats(d, d.z5 <= -2, "P2: 5日 z≤-2")
        stats(d, (d.chg5 > 0) & (d.etf5 > 0) & (d.main5 > 0), "P3: 三路同向流入")
        stats(d, (d.chg5 > 0) & (d.etf5 > 0), "P3: 两融↑+ETF申购")
        stats(d, (d.chg5 <= 0) & (d.etf5 > 0), "P3: 两融↓+ETF申购")
    # 测试集非重叠
    d = df[(df.trade_date >= "20220101") & (df.trade_date <= "20261130")]
    print("\n===== 测试集 · 每20个交易日取1天（非重叠）")
    stats(d, d.pct250 <= 10, "P2: 余额分位≤10", nl=True)
    stats(d, d.z5 >= 2, "P2: 5日 z≥2", nl=True)
    stats(d, (d.chg5 > 0) & (d.etf5 > 0) & (d.main5 > 0), "P3: 三路同向流入", nl=True)
    stats(d, (d.chg5 > 0) & (d.etf5 > 0), "P3: 两融↑+ETF申购", nl=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
