#!/usr/bin/env python3
"""market_top_trigger_search.py — 用客观顶/底 + 广度/跌停/过热搜索「减仓触发」

2026-12-03。先 ZigZag(10%) 定义顶/底，再搜索用户提出的模式：
  heat≥80 后，近 N 日出现 X 次「指数跌≥2% + 下跌家数占比≥阈值 + 跌停/涨停≥倍数」。
评估：命中顶部的召回率、触发精确率、触发次数；并列出命中/漏报的顶。

用法：
  python3 analysis/market_top_trigger_search.py
"""
from __future__ import annotations

import os
import sqlite3
import sys
from itertools import product

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import config  # noqa: E402
from analysis.market_turning_points import zigzag  # noqa: E402
from analysis.market_heat_store import latest  # noqa: E402

START, END = "20160101", "20261203"


def build():
    c = sqlite3.connect(config.DB_PATH)
    idx = pd.read_sql_query(
        "SELECT trade_date, close FROM sw_index_daily WHERE ts_code='000300.SH' "
        "AND trade_date BETWEEN ? AND ? ORDER BY trade_date",
        c, params=(START, END))
    br = pd.read_sql_query(
        "SELECT trade_date, COUNT(*) n, "
        "SUM(CASE WHEN pct_chg<0 THEN 1 ELSE 0 END) down, "
        "SUM(CASE WHEN pct_chg<=-9.8 THEN 1 ELSE 0 END) ld, "
        "SUM(CASE WHEN pct_chg>=9.8 THEN 1 ELSE 0 END) lu "
        "FROM stock_daily WHERE trade_date BETWEEN ? AND ? GROUP BY trade_date",
        c, params=(START, END))
    c.close()
    idx["ret1"] = idx.close.pct_change()
    df = idx.merge(br, on="trade_date", how="left")
    df["down_ratio"] = df.down / df.n
    df["heat"] = [ (latest(d) or {}).get("heat") for d in df.trade_date ]
    return df.dropna(subset=["ret1"]).reset_index(drop=True)


def tops():
    c = sqlite3.connect(config.DB_PATH)
    d = pd.read_sql_query(
        "SELECT trade_date, close FROM sw_index_daily WHERE ts_code='000300.SH' "
        "AND trade_date BETWEEN ? AND ? ORDER BY trade_date",
        c, params=(START, END))
    c.close()
    return [(k, dt) for k, dt, _ in zigzag(d.trade_date.tolist(),
                                           d.close.astype(float).tolist(), 0.10)
            if k == "top"]


def eval_rule(df, tops_list, heat_look, panic_window, min_panics,
              ret_th, down_th, ld_ratio):
    df = df.copy()
    df["panic"] = ((df.ret1 <= -ret_th) & (df.down_ratio >= down_th)
                   & (df.ld >= ld_ratio * df.lu.clip(lower=1)))
    df["panic_cnt"] = df.panic.rolling(panic_window, min_periods=1).sum()
    df["heat_recent"] = (df.heat >= 80).rolling(heat_look, min_periods=1).max().astype(bool)
    trig = df[(df.heat_recent) & (df.panic_cnt >= min_panics)].trade_date.tolist()
    top_dates = [pd.to_datetime(t) for t in tops_list]
    # 触发在顶部前 0~10 个自然日，或顶部后 5 日内（反应式）都算命中
    hit, missed = [], []
    for t in top_dates:
        near = [x for x in trig
                if -5 <= (pd.to_datetime(x) - t).days <= 10]
        (hit if near else missed).append(str(t.date()))
    return len(trig), len(hit), hit, missed, trig


def main() -> int:
    df = build()
    tl = [d for k, d in tops()]
    print(f"样本 {len(df)} 日 · 顶 {len(tl)} 个 · 顶日期 {tl}")
    rows = []
    for heat_look, win, mp, rt, dt, lr in product(
            (10, 20), (5, 10), (1, 2, 3), (0.02,), (0.75, 0.80, 0.85), (2, 3, 5)):
        ntrig, nhit, hit, miss, trig = eval_rule(
            df, tl, heat_look, win, mp, rt, dt, lr)
        if ntrig == 0:
            continue
        recall = nhit / len(tl)
        precision = nhit / max(1, len(set(hit)))
        rows.append({"heat_look": heat_look, "panic_win": win, "min_panics": mp,
                     "down_th": dt, "ld_ratio": lr, "triggers": ntrig,
                     "tops_hit": nhit, "recall": recall,
                     "hit_dates": len(set(hit))})
    r = pd.DataFrame(rows).sort_values(["recall", "triggers"], ascending=[False, True])
    print("\nTop combos (recall, fewer triggers preferred):")
    print(r.head(20).to_string(index=False))
    # 选一个平衡组合详细看
    for cfg in [dict(heat_look=20, panic_window=10, min_panics=2, ret_th=0.02, down_th=0.80, ld_ratio=3),
                dict(heat_look=20, panic_window=10, min_panics=3, ret_th=0.02, down_th=0.80, ld_ratio=3)]:
        ntrig, nhit, hit, miss, trig = eval_rule(df, tl, **cfg)
        print(f"\ncfg {cfg}: triggers={ntrig} hit={nhit}/{len(tl)} miss={miss}")
        print("trigger dates:", trig[:30])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
