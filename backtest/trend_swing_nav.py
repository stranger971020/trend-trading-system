#!/usr/bin/env python3
"""trend_swing_nav.py — Swing 20 日组合逐日净值 + 趋势 overlay

2026-12-03。主基线：swing 20 日 top20（2021/2023-24/2025-26）。
- 每 20 个交易日调仓，等权 top20；逐日按收盘价计算净值；0.15%/边成本；
- overlay 用 analysis.trend_state 的前一日状态调节总 exposure；
- 比较 base / price_only / trend_flow / trend_flow_dist。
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
from analysis.trend_state import build_history  # noqa: E402
from backtest.trend_overlay_backtest import BASE, exposure  # noqa: E402

HOLD = 20
COST = 0.0015


def load_preds(path):
    return pd.read_parquet(path)


def prices(codes):
    c = sqlite3.connect(config.DB_PATH)
    df = pd.read_sql_query(
        "SELECT trade_date, ts_code, close FROM stock_daily WHERE ts_code IN (%s)"
        % ",".join("?" * len(codes)), c, params=list(codes))
    c.close()
    return df.drop_duplicates(["trade_date", "ts_code"]).pivot(
        index="trade_date", columns="ts_code", values="close").sort_index()


def simulate(preds, px, states, policy, cost=COST):
    nav = [1.0]
    prev_mult = 1.0
    for seg, g in preds.groupby("segment"):
        dates = sorted(g.trade_date.unique().tolist())
        reb = dates[::HOLD]
        for j, d in enumerate(reb):
            day = g[g.trade_date == d].dropna(subset=["fwd20", "expect_ret"])
            if len(day) < 20:
                continue
            top = day.nlargest(20, "expect_ret").ts_code.tolist()
            end = reb[j + 1] if j + 1 < len(reb) else None
            hold = [x for x in px.index if x >= d and (end is None or x < end)]
            for i, dayx in enumerate(hold[1:], 1):
                prev = hold[i - 1]
                rets = []
                for c in top:
                    try:
                        a, b = px.at[prev, c], px.at[dayx, c]
                        if pd.notna(a) and pd.notna(b) and a > 0:
                            rets.append(b / a - 1)
                    except KeyError:
                        continue
                gross = float(np.mean(rets)) if rets else 0.0
                idx = px.index.get_loc(dayx)
                sday = px.index[idx - 1] if idx > 0 else None
                mult = 1.0 if policy == "base" else exposure(states.get(sday, {}), policy)
                turn = abs(mult - prev_mult)
                r = gross * mult - turn * cost
                nav.append(nav[-1] * (1 + r))
                prev_mult = mult
    return np.array(nav[1:])


def metrics(nav):
    rets = nav[1:] / nav[:-1] - 1
    years = len(rets) / 252
    return {"n": len(rets), "cagr": nav[-1] ** (1 / years) - 1 if years else np.nan,
            "mdd": float((nav / np.maximum.accumulate(nav) - 1).min()),
            "sharpe": rets.mean() / rets.std() * np.sqrt(252) if rets.std() else np.nan,
            "vol": rets.std() * np.sqrt(252)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", default="/tmp/swing_preds.parquet")
    ap.add_argument("--cost", type=float, default=COST)
    args = ap.parse_args(argv)
    preds = load_preds(args.preds)
    px = prices(preds.ts_code.unique())
    st = build_history("20200101", "20261202")
    states = {r.trade_date: r._asdict() for r in st.itertuples()}
    print(f"{len(preds):,} preds · {px.shape[0]} 日 · segments {preds.segment.unique()}")
    for pol in ("base", "price_only", "trend_flow", "trend_flow_dist",
                 "dist_only", "flow_dist_only"):
        m = metrics(simulate(preds, px, states, pol, args.cost))
        print(f"{pol:16} n={m['n']} CAGR {m['cagr']*100:7.2f}% MDD {m['mdd']*100:7.2f}% "
              f"Sharpe {m['sharpe']:5.2f} vol {m['vol']*100:5.2f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
