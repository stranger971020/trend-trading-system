#!/usr/bin/env python3
"""trend_overlay_backtest.py — 趋势状态 overlay（V6 5 日 sleeve 执行层）

2026-12-03。用 analysis.trend_state 的 trailing 状态调节 V6 sleeve 的总 exposure：
  · 基线：5 sleeve × 20%，满 exposure；
  · price_only：UP_STRONG 1.0 / UP_EARLY .85 / RANGE .6 / DOWN .3 / PANIC .1；
  · trend_flow：price_only ± flow CONFIRM/DIVERGE；
  · trend_flow_dist：再叠加 distribution HIGH/WATCH、recovery。
成本：按 exposure 变化 × 组合市值 × bps（默认 15bp/边，近似）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from analysis.trend_state import build_history  # noqa: E402
from backtest.v6_daily_nav_overlay import (  # noqa: E402
    HOLD, SLEEVE, cohort_returns, load_trades, price_panel)

BASE = {"UP_STRONG": 1.0, "UP_EARLY": 0.85, "RANGE": 0.6, "DOWN": 0.3, "PANIC": 0.1}


def exposure(state: dict, policy: str) -> float:
    if not state:
        return 1.0
    x = BASE.get(state.get("trend_state"), 0.6)
    if policy in ("trend_flow", "trend_flow_dist"):
        f = state.get("flow_confirmation")
        if f == "CONFIRM":
            x += 0.1
        elif f == "DIVERGE":
            x -= 0.1
        if not state.get("flow_usable", True):
            x = min(x, 0.7)
    if policy in ("dist_only", "flow_dist_only"):
        x = 1.0
        if policy == "flow_dist_only":
            f = state.get("flow_confirmation")
            x += 0.1 if f == "CONFIRM" else (-0.1 if f == "DIVERGE" else 0)
        d = state.get("distribution_risk")
        x -= 0.2 if d == "HIGH" else (0.1 if d == "WATCH" else 0)
        return float(np.clip(x, 0, 1))
    if policy == "trend_flow_dist":
        d = state.get("distribution_risk")
        if d == "HIGH":
            x -= 0.2
        elif d == "WATCH":
            x -= 0.1
        if state.get("recovery_state") == "STABILIZING":
            x += 0.1
    return float(np.clip(x, 0.0, 1.0))


def simulate(cal, cohorts, crets, states, policy, cost=0.0015):
    nav = [1.0]
    idx = {d: i for i, d in enumerate(cal)}
    active = []
    prev_mult = 1.0
    for i, day in enumerate(cal):
        active = [e for e in active if idx[day] - idx[e] <= HOLD]
        # 决策只能用前一交易日收盘后的状态（避免用当日收盘预测当日收益）
        sday = cal[i - 1] if i > 0 else None
        mult = 1.0 if policy == "base" else exposure(states.get(sday, {}), policy)
        w = SLEEVE * mult
        tot = w * len(active)
        scale = 1 / tot if tot > 1 else 1
        r = 0.0
        for e in active:
            ret = crets.get(e, {}).get(day)
            if ret is not None:
                r += w * scale * ret
        turnover = abs(mult - prev_mult) * min(1.0, tot)
        r -= turnover * cost
        nav.append(nav[-1] * (1 + r))
        prev_mult = mult
        if day in cohorts:
            active.append(day)
    return np.array(nav[1:])


def metrics(nav):
    rets = nav[1:] / nav[:-1] - 1
    years = len(rets) / 252
    return {"cagr": nav[-1] ** (1 / years) - 1 if years else np.nan,
            "mdd": float((nav / np.maximum.accumulate(nav) - 1).min()),
            "sharpe": rets.mean() / rets.std() * np.sqrt(252) if rets.std() else np.nan,
            "vol": rets.std() * np.sqrt(252)}


def run(paths, policy, cost):
    dfs = []
    for p in paths:
        dfs.append(load_trades(p))
    tr = pd.concat(dfs, ignore_index=True).drop_duplicates(["trade_date", "ts_code"])
    p = price_panel(tr)
    cal = [d for d in p.index if tr.trade_date.min() <= d <= tr.trade_date.max()]
    cohorts = {d: list(g.ts_code) for d, g in tr.groupby("trade_date")}
    crets = cohort_returns(p, cohorts, cal)
    st = build_history("20240101", cal[-1])
    states = {r.trade_date: r._asdict() for r in st.itertuples()}
    return metrics(simulate(cal, cohorts, crets, states, policy, cost)), len(cal)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--trades", nargs="+", default=[
        "backtest/v6_final_20260806.json", "backtest/v6_prod_20260802.json"])
    ap.add_argument("--cost", type=float, default=0.0015)
    args = ap.parse_args(argv)
    base, n = run(args.trades, "base", args.cost)
    print(f"{len(args.trades)} files · {n} 日 · cost={args.cost*100:.2f}%/边")
    print(f"{'base':16} CAGR {base['cagr']*100:7.2f}% MDD {base['mdd']*100:7.2f}% "
          f"Sharpe {base['sharpe']:5.2f} vol {base['vol']*100:5.2f}%")
    for pol in ("price_only", "trend_flow", "trend_flow_dist", "dist_only", "flow_dist_only"):
        m, _ = run(args.trades, pol, args.cost)
        print(f"{pol:16} CAGR {m['cagr']*100:7.2f}% MDD {m['mdd']*100:7.2f}% "
              f"Sharpe {m['sharpe']:5.2f} vol {m['vol']*100:5.2f}% | "
              f"ΔCAGR {(m['cagr']-base['cagr'])*100:+6.2f}pp "
              f"ΔMDD {(m['mdd']-base['mdd'])*100:+5.2f}pp")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
