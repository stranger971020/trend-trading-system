#!/usr/bin/env python3
"""market_overheat_model.py — 系统性「过热预警」复合模型 + 样本外验证

2026-12-03。不再用单一 z≥2，而是把「仓位/价格/广度/资金」合成 0-100 热度分：
  仓位：两融余额 250 日分位、融资买入强度分位
  加速：两融 5 日变化分位
  价格：沪深300 相对 MA20 偏离分位、60 日涨幅分位
  交易：指数成交额/20日均值分位
  广度：上涨家数占比分位
  资金：ETF 5 日净申购分位、主力流 5 日净额分位
每个分位都用「过去 250 日滚动」计算（不看未来），等权平均。
训练 2015-2021 选阈值，测试 2022-2026 不调参；另做非重叠验证。

用法：
  python3 analysis/market_overheat_model.py
"""
from __future__ import annotations

import os
import sqlite3
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import config  # noqa: E402
from analysis.margin_flow_crosscheck import etf_netbuy, mainflow_df  # noqa: E402
from analysis.margin_market_store import load_market  # noqa: E402


def roll_pct(s: pd.Series, window: int = 250, minp: int = 120) -> pd.Series:
    return s.rolling(window, min_periods=minp).apply(
        lambda x: (x <= x[-1]).mean() * 100, raw=True)


def etf_breadth() -> pd.DataFrame:
    c = sqlite3.connect(config.DB_PATH)
    sh = pd.read_sql_query(
        "SELECT trade_date, ts_code, fd_share FROM etf_share", c)
    c.close()
    if sh.empty:
        return pd.DataFrame(columns=["trade_date", "etf_breadth"])
    sh = sh.drop_duplicates(["trade_date", "ts_code"])
    p = sh.pivot(index="trade_date", columns="ts_code", values="fd_share").sort_index().ffill()
    d = p.diff()
    n = d.notna().sum(axis=1)
    up = (d > 0).sum(axis=1)
    b = (up / n.replace(0, np.nan)).rename("etf_breadth").reset_index()
    b.columns = ["trade_date", "etf_breadth"]
    return b


def breadth() -> pd.DataFrame:
    c = sqlite3.connect(config.DB_PATH)
    df = pd.read_sql_query(
        "SELECT trade_date, "
        "SUM(CASE WHEN pct_chg>0 THEN 1 ELSE 0 END)*1.0/COUNT(*) AS up_ratio "
        "FROM stock_daily GROUP BY trade_date ORDER BY trade_date", c)
    c.close()
    return df


def build(extended: bool = True) -> pd.DataFrame:
    idx = pd.read_sql_query(
        "SELECT trade_date, close, amount FROM sw_index_daily "
        "WHERE ts_code='000300.SH' ORDER BY trade_date",
        sqlite3.connect(config.DB_PATH))
    m = load_market()
    m["total"] = (m.rzye + m.rqye) / 1e8
    m["chg5"] = m.total.pct_change(5) * 100
    m["buy_int"] = m.rzmre / (m.rzye + 1e-9) * 100
    e = etf_netbuy()
    e["etf5"] = e.etf_netbuy_yi.rolling(5).sum()
    eb = etf_breadth()
    mf = mainflow_df()
    br = breadth()
    df = (idx.merge(m, on="trade_date", how="left")
             .merge(e[["trade_date", "etf5"]], on="trade_date", how="left")
             .merge(eb, on="trade_date", how="left")
             .merge(mf, on="trade_date", how="left")
             .merge(br, on="trade_date", how="left"))
    df = df[df.trade_date >= "20150817"].copy()
    df["ma20"] = df.close.rolling(20).mean()
    df["ext20"] = df.close / df.ma20 - 1
    df["ret60"] = df.close / df.close.shift(60) - 1
    df["amt_ratio"] = df.amount / df.amount.rolling(20).mean()
    df["ma60"] = df.close.rolling(60).mean()
    df["ma60_dev"] = df.close / df.ma60 - 1
    df["ret20"] = df.close / df.close.shift(20) - 1
    df["pos250"] = ((df.close - df.close.rolling(250, min_periods=120).min()) /
                    (df.close.rolling(250, min_periods=120).max() -
                     df.close.rolling(250, min_periods=120).min()) * 100)
    comps = {
        "margin_level": roll_pct(df.total),
        "margin_chg5": roll_pct(df.chg5),
        "margin_buy": roll_pct(df.buy_int),
        "price_ext": roll_pct(df.ext20),
        "ret60": roll_pct(df.ret60),
        "turnover": roll_pct(df.amt_ratio),
        "etf5": roll_pct(df.etf5),
        "main5": roll_pct(df.main5),
        "breadth": roll_pct(df.up_ratio),
    }
    if extended:
        comps.update({
            "pos250": df.pos250,
            "ma60_dev": roll_pct(df.ma60_dev),
            "ret20": roll_pct(df.ret20),
        })
    for k, v in comps.items():
        df[f"p_{k}"] = v
    pcols = [f"p_{k}" for k in comps]
    df["heat"] = df[pcols].mean(axis=1, skipna=True)
    df["n_comp"] = df[pcols].notna().sum(axis=1)
    df.loc[df.n_comp < 6, "heat"] = np.nan
    # 目标
    df["fwd5"] = df.close.shift(-5) / df.close - 1
    df["fwd20"] = df.close.shift(-20) / df.close - 1
    fmin = df.close.shift(-19).rolling(20, min_periods=1).min()
    df["dd20"] = fmin / df.close - 1
    return df


def episodes(dates) -> int:
    last, n = None, 0
    for d in dates:
        if last is None or (pd.to_datetime(d) - pd.to_datetime(last)).days > 20:
            n += 1
        last = d
    return n


def show(df, mask, label, nl=False):
    d = df[mask].dropna(subset=["fwd20"]).copy()
    if nl:
        d = d.iloc[::20]
    if len(d) < 3:
        return
    print(f"{label:22} n={len(d):4d} 段={episodes(d.trade_date):2d} · "
          f"5日 {d.fwd5.mean()*100:+.2f}% P(跌≥5%) {(d.fwd5<=-.05).mean():.0%} · "
          f"20日 {d.fwd20.mean()*100:+.2f}% P(涨≥10%) {(d.fwd20>=.10).mean():.0%} · "
          f"P(回撤≥10%) {(d.dd20<=-.10).mean():.0%}")


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--update", action="store_true", help="只更新 data_storage/market_heat.csv")
    ap.add_argument("--basic", action="store_true", help="仅用原 9 项（不含250日位置/MA60/20日趋势）")
    args = ap.parse_args()
    df = build(extended=not args.basic)
    if args.update:
        cols = ["trade_date", "heat", "n_comp"] + [c for c in df.columns if c.startswith("p_")]
        out = df.dropna(subset=["heat"])[cols]
        p = os.path.join(config.DATA_DIR, "market_heat.csv")
        out.to_csv(p, index=False)
        print(f"✅ 过热复合分已更新: {p} ({len(out)} 日, 最新 {out.trade_date.max()})")
        return 0
    train = df[(df.trade_date >= "20150817") & (df.trade_date <= "20211231")]
    test = df[(df.trade_date >= "20220101") & (df.trade_date <= "20261130")]
    print(f"训练 {len(train)} 日 · 测试 {len(test)} 日")
    print("\n===== 训练 2015-2021：阈值敏感性（只看训练，不碰测试）")
    show(train, pd.Series(True, index=train.index), "全样本")
    for th in (70, 75, 80, 85, 90):
        show(train, train.heat >= th, f"heat≥{th}")
    print("\n===== 测试 2022-2026：固定阈值")
    show(test, pd.Series(True, index=test.index), "全样本")
    for th in (75, 80, 85, 90):
        show(test, test.heat >= th, f"heat≥{th}")
    print("\n===== 测试集非重叠（每20日取1天）")
    for th in (80, 85, 90):
        show(test, test.heat >= th, f"heat≥{th}", nl=True)
    # 当前
    last = df.dropna(subset=["heat"]).tail(1)
    if len(last):
        r = last.iloc[0]
        print(f"\n当前 {r.trade_date}: heat={r.heat:.1f} · "
              f"margin_level={r.p_margin_level:.0f} · margin_chg5={r.p_margin_chg5:.0f} · "
              f"price_ext={r.p_price_ext:.0f} · ret60={r.p_ret60:.0f} · "
              f"turnover={r.p_turnover:.0f} · etf5={r.p_etf5:.0f} · "
              f"main5={r.p_main5:.0f} · breadth={r.p_breadth:.0f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
