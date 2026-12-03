#!/usr/bin/env python3
"""strategy_split_backtest.py — 趋势轨/反转轨 独立回测（现有 V6 选股拆分）

2026-12-03。不是把两轨相加，而是分别看：
  trend = gate_engine momentum/breakout 的 V6 选中交易
  reversal = gate_engine reversion 的 V6 选中交易
各自用 5 日 sleeve 逐日 NAV（未计成本；现有引擎无成本）。
注意：这是对现有混合路由产出的拆分，不是独立重训的 Top-N；用于首轮对照。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from backtest.v6_daily_nav_overlay import (  # noqa: E402
    cohort_returns, load_trades, metrics, price_panel, simulate)


def run(tr, tag):
    p = price_panel(tr)
    cal = [d for d in p.index if tr.trade_date.min() <= d <= tr.trade_date.max()]
    cohorts = {d: list(g.ts_code) for d, g in tr.groupby("trade_date")}
    crets = cohort_returns(p, cohorts, cal)
    nav = simulate(cal, cohorts, crets, "base")
    m = metrics(nav)
    print(f"{tag:18} {len(tr):4d} 笔/{len(cohorts):3d} 天 · "
          f"CAGR {m['cagr']*100:7.2f}% MDD {m['mdd']*100:7.2f}% "
          f"Sharpe {m['sharpe']:5.2f} vol {m['vol']*100:5.2f}%")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--trades", nargs="+", default=[
        "backtest/v6_final_20260806.json", "backtest/v6_prod_20260802.json"])
    args = ap.parse_args(argv)
    dfs = [load_trades(p) for p in args.trades]
    allt = pd.concat(dfs, ignore_index=True).drop_duplicates(["trade_date", "ts_code"])
    for tag, d in (("combined", allt), ("final", dfs[0]), ("prod", dfs[-1])):
        trend = d[d.gate_engine.isin(["momentum", "breakout"])].copy()
        rev = d[d.gate_engine == "reversion"].copy()
        print(f"\n== {tag}")
        run(trend, "trend")
        run(rev, "reversal")
        run(d, "mixed(baseline)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
