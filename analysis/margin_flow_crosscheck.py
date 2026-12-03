#!/usr/bin/env python3
"""margin_flow_crosscheck.py — 两融 × ETF 净申购 × 指数 交叉验证（P3）

2026-12-03。数据：
  · 两融：margin_market.csv（交易所汇总，T-1 对齐）
  · ETF 净申购：etf_share 11 只核心池 × etf_daily 收盘（份额变化×价格）
  · 指数：沪深300
  · 主力流：moneyflow_cache 目前仅 ~480 只/日且多为 0，暂不纳入（避免假信号）

输出：
  · 两融 5 日变化 × ETF 5 日净申购 的四象限，未来 20 日指数收益/回撤
  · 政策事件（policy.db 的宏观类 event_type）前后两融变化（描述性）

用法：
  python3 analysis/margin_flow_crosscheck.py
"""
from __future__ import annotations

import os
import sqlite3
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import config  # noqa: E402
from analysis.margin_market_store import load_market  # noqa: E402

POLICY_DB = os.path.expanduser("~/projects/policy-signal/db/policy.db")
MACRO_EVENTS = ("rule_change", "national_team", "monetary", "liquidity_spiral",
                "swap_facility", "buyback_loan", "reform", "long_money")


def etf_netbuy() -> pd.DataFrame:
    c = sqlite3.connect(config.DB_PATH)
    sh = pd.read_sql_query(
        "SELECT trade_date, ts_code, fd_share FROM etf_share ORDER BY trade_date", c)
    px = pd.read_sql_query(
        "SELECT trade_date, ts_code, close FROM etf_daily ORDER BY trade_date", c)
    c.close()
    if sh.empty:
        return pd.DataFrame(columns=["trade_date", "etf_netbuy_yi"])
    sh = sh.drop_duplicates(["trade_date", "ts_code"])
    p = sh.pivot(index="trade_date", columns="ts_code", values="fd_share")
    p = p.sort_index().ffill()
    d = p.diff()  # 万份
    px = px.drop_duplicates(["trade_date", "ts_code"]).pivot(
        index="trade_date", columns="ts_code", values="close").reindex(p.index).ffill()
    # Δ万份 × 10000 份 × 价格 / 1e8 = Δ*price/1e4 亿元
    net = (d * px / 1e4).sum(axis=1)
    n_etf = p.notna().sum(axis=1)   # 当日有份额数据的 ETF 数
    # ETF 份额 T+1 发布：t 日可用的净申购是 t-1 份额变化 → 滞后一日
    net = net.shift(1)
    n_etf = n_etf.shift(1)
    return pd.DataFrame({"trade_date": net.index,
                         "etf_netbuy_yi": net.values,
                         "n_etf": n_etf.values})


def mainflow_df() -> pd.DataFrame:
    p = os.path.join(config.DATA_DIR, "moneyflow_market.csv")
    if not os.path.exists(p):
        return pd.DataFrame(columns=["trade_date", "main5"])
    df = pd.read_csv(p, dtype={"trade_date": str}).sort_values("trade_date")
    col = "main_net_yi" if "main_net_yi" in df.columns else "net_mf_yi"
    df["main5"] = df[col].rolling(5).sum()
    return df[["trade_date", "main5"]]


def index_df() -> pd.DataFrame:
    c = sqlite3.connect(config.DB_PATH)
    df = pd.read_sql_query(
        "SELECT trade_date, close FROM sw_index_daily WHERE ts_code='000300.SH' "
        "ORDER BY trade_date", c)
    c.close()
    df["fwd20"] = df.close.shift(-20) / df.close - 1
    fmin = df.close.shift(-19).rolling(20, min_periods=1).min()
    df["dd20"] = fmin / df.close - 1
    return df


def main() -> int:
    m = load_market()
    m["total"] = (m.rzye + m.rqye) / 1e8
    m["chg5"] = m.total.pct_change(5) * 100
    m = m[["trade_date", "total", "chg5"]]
    e = etf_netbuy()
    e["etf5"] = e.etf_netbuy_yi.rolling(5).sum()
    idx = index_df()
    mf = mainflow_df()
    df = m.merge(e, on="trade_date", how="inner").merge(
        mf, on="trade_date", how="left").merge(
        idx[["trade_date", "close", "fwd20", "dd20"]], on="trade_date", how="inner")
    df = df[(df.n_etf >= 10)].dropna(subset=["chg5", "etf5", "fwd20"])
    print(f"样本 {len(df)} 日 · {df.trade_date.min()} → {df.trade_date.max()}")

    def stat(mask, label):
        d = df[mask]
        if len(d) < 5:
            return
        print(f"{label:22} n={len(d):3d} · 未来20日 {d.fwd20.mean()*100:+.2f}% · "
              f"P(涨≥10%) {(d.fwd20>=0.10).mean():.0%} · "
              f"P(回撤≥10%) {(d.dd20<=-0.10).mean():.0%}")

    stat(pd.Series(True, index=df.index), "全样本")
    stat((df.chg5 > 0) & (df.etf5 > 0), "两融↑ + ETF申购↑")
    stat((df.chg5 > 0) & (df.etf5 <= 0), "两融↑ + ETF赎回")
    stat((df.chg5 <= 0) & (df.etf5 > 0), "两融↓ + ETF申购")
    stat((df.chg5 <= 0) & (df.etf5 <= 0), "两融↓ + ETF赎回")
    print(f"相关：两融5日 vs ETF5日 {df.chg5.corr(df.etf5):+.2f}（Pearson）")
    if "main5" in df and df.main5.notna().any():
        d2 = df.dropna(subset=["main5"])
        print(f"\n三路资金（两融/ETF/主力流，n={len(d2)}）：")
        stat2 = lambda mask, label: (
            (lambda x: print(
                f"{label:20} n={len(x):3d} · 未来20日 {x.fwd20.mean()*100:+.2f}% · "
                f"P(涨≥10%) {(x.fwd20>=0.10).mean():.0%} · "
                f"P(回撤≥10%) {(x.dd20<=-0.10).mean():.0%}"))(d2[mask])
            if len(d2[mask]) >= 5 else None)
        stat2((d2.chg5 > 0) & (d2.etf5 > 0) & (d2.main5 > 0), "三路同向流入")
        stat2((d2.chg5 <= 0) & (d2.etf5 <= 0) & (d2.main5 <= 0), "三路同向流出")
        stat2((d2.chg5 > 0) & (d2.etf5 < 0) & (d2.main5 < 0), "杠杆独进/机构撤")
        stat2((d2.chg5 < 0) & (d2.etf5 > 0) & (d2.main5 > 0), "去杠杆/机构托底")
        print(f"相关：两融 vs 主力流 {d2.chg5.corr(d2.main5):+.2f} · "
              f"ETF vs 主力流 {d2.etf5.corr(d2.main5):+.2f}")

    # 政策事件前后两融变化（描述性）
    try:
        p = sqlite3.connect(POLICY_DB)
        ev = pd.read_sql_query(
            "SELECT p.pub_date, e.event_type FROM policy_events e "
            "JOIN policy_items p ON p.item_hash=e.item_hash "
            "WHERE p.level IN ('L1','L2')", p)
        p.close()
        ev["date"] = ev.pub_date.str.replace("-", "")
        ev = ev[ev.event_type.isin(MACRO_EVENTS)].drop_duplicates(["date", "event_type"])
        mm = load_market()
        mm["total"] = (mm.rzye + mm.rqye) / 1e8
        mm["chg5"] = mm.total.pct_change(5) * 100
        mp = dict(zip(mm.trade_date, mm.chg5))
        rows = []
        for _, r in ev.iterrows():
            d = r.date
            # 事件前一交易日 / 后一交易日（用两融日期序列近似）
            ds = [x for x in mm.trade_date if x <= d]
            if not ds:
                continue
            i = mm.trade_date.tolist().index(ds[-1])
            if i + 5 < len(mm):
                rows.append({"type": r.event_type, "date": d,
                             "pre5": mm.chg5.iloc[i],
                             "post5": (mm.total.iloc[i + 5] / mm.total.iloc[i] - 1) * 100})
        if rows:
            r = pd.DataFrame(rows)
            print("\n政策事件（宏观类）前后两融：")
            print(r.groupby("type").agg(n=("date", "size"),
                                        pre5=("pre5", "mean"),
                                        post5=("post5", "mean")).round(2).to_string())
    except Exception as e:  # noqa: BLE001
        print(f"政策事件分析跳过: {e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
