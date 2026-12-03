#!/usr/bin/env python3
"""margin_market_extreme.py — 两融 → 大盘极端行情/情绪过热过冷预警

2026-12-03。口径：
  · 市场级两融（融资+融券）从 margin_cache 聚合，t 日指标用 t-1 两融（T+1 发布）。
  · 指标：余额 250 日分位、5/20 日变化、5 日变化 z（120 日）、融资买入强度
    = Σrzmre/Σrzye、融券占比。
  · 结果：沪深300 未来 5/20 日收益、未来 20 日最大回撤；定义极端：
    5日跌≤-5%、5日涨≥+5%、20日回撤≤-10%、20日涨≥+10%。
  · 用滚动分位/滚动 z（不看未来），比较高/低杠杆状态的极端事件概率与 lift。

用法：
  python3 analysis/margin_market_extreme.py --start 20150101 --end 20261130
"""
from __future__ import annotations

import argparse
import os
import sqlite3
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import config  # noqa: E402


def load_index(code: str) -> pd.DataFrame:
    c = sqlite3.connect(config.DB_PATH)
    df = pd.read_sql_query(
        "SELECT trade_date, close FROM sw_index_daily WHERE ts_code=? "
        "ORDER BY trade_date", c, params=(code,))
    c.close()
    return df.drop_duplicates("trade_date")


def load_margin() -> pd.DataFrame:
    """优先读 Tushare margin 市场汇总（含 rzche，2015 起全覆盖）；
    没有则退回 margin_cache 逐股聚合。"""
    p = os.path.join(config.DATA_DIR, "margin_market.csv")
    if os.path.exists(p):
        df = pd.read_csv(p, dtype={"trade_date": str})
        df = df.rename(columns={"rzye": "rz", "rqye": "rq", "rzmre": "rm"})
        return df[["trade_date", "rz", "rq", "rm"]].dropna()
    c = sqlite3.connect(config.DB_PATH)
    df = pd.read_sql_query(
        "SELECT trade_date, SUM(rzye) rz, SUM(COALESCE(rqye,0)) rq, "
        "SUM(rzmre) rm, COUNT(*) n FROM margin_cache "
        "GROUP BY trade_date HAVING COUNT(*)>=800 ORDER BY trade_date", c)
    c.close()
    return df


def build(start: str, end: str) -> pd.DataFrame:
    idx = load_index("000300.SH")
    idx = idx[(idx.trade_date >= start) & (idx.trade_date <= end)].reset_index(drop=True)
    idx["close"] = idx["close"].astype(float)
    m = load_margin()
    # t 日指标 ← t-1 两融：映射到下一交易日
    cal = idx.trade_date.tolist()
    nxt = {d: cal[i + 1] for i, d in enumerate(cal[:-1])}
    m["feature_date"] = m.trade_date.map(nxt)
    m = m.dropna(subset=["feature_date"])
    m["total"] = (m.rz + m.rq) / 1e8
    m["buy_intensity"] = m.rm / (m.rz + 1e-9) * 100
    m["short_ratio"] = m.rq / (m.rz + m.rq + 1e-9) * 100
    m["chg5"] = m.total.pct_change(5) * 100
    m["chg20"] = m.total.pct_change(20) * 100
    m["z5"] = (m.chg5 - m.chg5.rolling(120, min_periods=60).mean()) / \
              m.chg5.rolling(120, min_periods=60).std()
    m["pct250"] = m.total.rolling(250, min_periods=120).apply(
        lambda x: (x <= x[-1]).mean() * 100, raw=True)
    m["buy_pct"] = m.buy_intensity.rolling(250, min_periods=120).apply(
        lambda x: (x <= x[-1]).mean() * 100, raw=True)
    f = m[["feature_date", "total", "chg5", "chg20", "z5", "pct250",
           "buy_intensity", "buy_pct", "short_ratio"]].rename(
        columns={"feature_date": "trade_date"})
    df = idx.merge(f, on="trade_date", how="left")
    df["fwd5"] = df.close.shift(-5) / df.close - 1
    df["fwd20"] = df.close.shift(-20) / df.close - 1
    # 未来 20 日最大回撤（含当日收盘，负值）
    fwd_min = df.close.shift(-19).rolling(20, min_periods=1).min()
    df["dd20"] = fwd_min / df.close - 1
    return df.dropna(subset=["fwd5"])


def stats(df: pd.DataFrame, mask: pd.Series, label: str):
    d = df[mask]
    if len(d) < 10:
        return None
    return {
        "label": label, "n": len(d),
        "fwd5": d.fwd5.mean() * 100,
        "fwd20": d.fwd20.mean() * 100,
        "dd20": d.dd20.mean() * 100,
        "p_drop5": (d.fwd5 <= -0.05).mean() * 100,
        "p_rise5": (d.fwd5 >= 0.05).mean() * 100,
        "p_dd10": (d.dd20 <= -0.10).mean() * 100,
        "p_up20_10": (d.fwd20 >= 0.10).mean() * 100,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="20150101")
    ap.add_argument("--end", default="20261130")
    args = ap.parse_args(argv)
    df = build(args.start, args.end)
    print(f"样本 {len(df)} 日 · {df.trade_date.min()} → {df.trade_date.max()}")
    base = stats(df, pd.Series(True, index=df.index), "全样本")
    rows = [base]
    for col, hi, lo in (("z5", 2, -2), ("pct250", 90, 10)):
        rows.append(stats(df, df[col] >= hi, f"{col}≥{hi}"))
        rows.append(stats(df, df[col] <= lo, f"{col}≤{lo}"))
    # 融资买入强度：高/低 20%
    rows.append(stats(df, df.buy_pct >= 80, "买入强度分位≥80"))
    rows.append(stats(df, df.buy_pct <= 20, "买入强度分位≤20"))
    out = pd.DataFrame([r for r in rows if r])
    print(out.to_string(index=False, float_format=lambda x: f"{x:+.2f}"))
    # 相关性（Spearman）
    for col in ("z5", "pct250", "buy_intensity", "short_ratio"):
        s = df[[col, "fwd5", "fwd20", "dd20"]].dropna()
        print(f"{col}: IC5={s[col].corr(s.fwd5, method='spearman'):+.3f} "
              f"IC20={s[col].corr(s.fwd20, method='spearman'):+.3f} "
              f"ICdd={s[col].corr(s.dd20, method='spearman'):+.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
