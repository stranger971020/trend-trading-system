#!/usr/bin/env python3
"""v6_daily_nav_overlay.py — V6 组合逐日净值 + 过热/过冷 overlay（2026-12-03）

用 V6 历史每日选股（daily_trades）重建逐日持仓净值：
  · 每个交易日选出的股票等权组成一个 5 日 sleeve；
  · 组合最多 5 个 sleeve（每日新进 1 个、5 日后退出），每 sleeve 目标 20%；
  · 每日按收盘价计算 sleeve 内等权日收益，组合日收益=各 sleeve 目标权重×日收益，现金收益 0；
  · overlay 只改「新进 sleeve」的 exposure：heat≥80→0.5/0、65-80→0.8、过冷→1.2（超 100% 时按比例压缩）。
比较逐日 CAGR、最大回撤、Sharpe、波动、胜率。未计交易成本/滑点。

用法：
  python3 backtest/v6_daily_nav_overlay.py --trades backtest/v6_final_20260806.json
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import config  # noqa: E402
from analysis.market_heat_store import latest  # noqa: E402

HOLD = 5
SLEEVE = 1.0 / HOLD


def load_trades(path: str) -> pd.DataFrame:
    d = json.load(open(path))
    tr = pd.DataFrame(d["daily_trades"])
    return tr.dropna(subset=["trade_date", "ts_code"])


def price_panel(tr: pd.DataFrame):
    codes = sorted(tr.ts_code.unique())
    c = sqlite3.connect(config.DB_PATH)
    px = pd.read_sql_query(
        "SELECT trade_date, ts_code, close FROM stock_daily WHERE ts_code IN (%s)"
        % ",".join("?" * len(codes)), c, params=codes)
    c.close()
    px = px.drop_duplicates(["trade_date", "ts_code"])
    p = px.pivot(index="trade_date", columns="ts_code", values="close").sort_index()
    return p


def cohort_returns(p: pd.DataFrame, cohorts: dict[str, list[str]], cal: list[str]):
    """{entry_date: {day: equal-weight daily return}}，持有 5 个交易日。"""
    out = {}
    idx = {d: i for i, d in enumerate(cal)}
    for entry, codes in cohorts.items():
        if entry not in idx:
            continue
        i = idx[entry]
        window = cal[i + 1:i + 1 + HOLD]
        rets = {}
        for j, day in enumerate(window):
            prev = cal[idx[day] - 1]
            vals = []
            for c in codes:
                try:
                    a, b = p.at[prev, c], p.at[day, c]
                    if pd.notna(a) and pd.notna(b) and a > 0:
                        vals.append(b / a - 1)
                except KeyError:
                    continue
            rets[day] = float(np.mean(vals)) if vals else 0.0
        out[entry] = rets
    return out


def exposure(date: str, rule: str) -> float:
    h = latest(date) or {}
    heat = float(h.get("heat") or 0)
    pct = float(h.get("p_margin_level") or 100)
    if rule == "heat80_half":
        return 0.5 if heat >= 80 else (0.8 if heat >= 65 else 1.0)
    if rule == "heat80_zero":
        return 0.0 if heat >= 80 else (0.8 if heat >= 65 else 1.0)
    if rule == "heat75_half":
        return 0.5 if heat >= 75 else 1.0
    if rule == "oversold_add12":
        return 1.2 if pct <= 10 else 1.0
    return 1.0


def daily_mult(day: str, rule: str, state: dict) -> float:
    h = latest(day) or {}
    heat = float(h.get("heat") or 0)
    if rule == "all_half":
        return 0.5 if heat >= 80 else (0.8 if heat >= 65 else 1.0)
    if rule == "all_zero":
        return 0.0 if heat >= 80 else (0.8 if heat >= 65 else 1.0)
    if rule == "all_trim20":
        return 0.8 if heat >= 80 else 1.0
    if rule == "all_trim30":
        return 0.7 if heat >= 80 else 1.0
    if rule == "all_hyst50":
        if heat >= 80:
            state["derisk"] = True
        elif heat < 65:
            state["derisk"] = False
        return 0.5 if state.get("derisk") else 1.0
    return 1.0


def simulate(cal, cohorts, crets, rule):
    nav = [1.0]
    state = {}
    idx = {d: i for i, d in enumerate(cal)}
    active = []  # (entry, codes, exposure)
    for day in cal:
        # 清理到期 sleeve（持有满 5 日）
        active = [a for a in active if idx[day] - idx[a[0]] <= HOLD]
        weights = {e: SLEEVE * exp for e, _, exp in active}
        if rule.startswith("all_"):
            mult = daily_mult(day, rule, state)
            weights = {e: w * mult for e, w in weights.items()}
        tot = sum(weights.values())
        scale = 1.0 / tot if tot > 1 else 1.0
        r = 0.0
        for entry, codes, exp in active:
            ret = crets.get(entry, {}).get(day)
            if ret is not None:
                r += weights[entry] * scale * ret
        nav.append(nav[-1] * (1 + r))
        # 当天收盘新进 sleeve（下一交易日开始贡献）
        if day in cohorts:
            active.append((day, cohorts[day], exposure(day, rule)))
    return np.array(nav[1:])


def metrics(nav: np.ndarray) -> dict:
    if len(nav) < 2:
        return {}
    rets = nav[1:] / nav[:-1] - 1
    years = len(rets) / 252
    cagr = nav[-1] ** (1 / years) - 1 if years > 0 else np.nan
    mdd = float((nav / np.maximum.accumulate(nav) - 1).min())
    sharpe = rets.mean() / rets.std() * np.sqrt(252) if rets.std() else np.nan
    return {"n": len(rets), "cagr": cagr, "mdd": mdd, "sharpe": sharpe,
            "vol": rets.std() * np.sqrt(252), "win": float((rets > 0).mean())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trades", default="backtest/v6_final_20260806.json")
    args = ap.parse_args(argv)
    tr = load_trades(args.trades)
    p = price_panel(tr)
    cal = [d for d in p.index if d >= tr.trade_date.min() and d <= tr.trade_date.max()]
    cohorts = {d: list(g.ts_code) for d, g in tr.groupby("trade_date")}
    crets = cohort_returns(p, cohorts, cal)
    print(f"{args.trades}: {len(tr)} 笔 / {len(cohorts)} 天 / {len(cal)} 个交易日 · "
          f"{cal[0]} ~ {cal[-1]}")
    base = metrics(simulate(cal, cohorts, crets, "base"))
    print(f"{'base':18} CAGR {base['cagr']*100:7.2f}% MDD {base['mdd']*100:7.2f}% "
          f"Sharpe {base['sharpe']:5.2f} vol {base['vol']*100:5.2f}%")
    for rule in ("heat80_half", "heat80_zero", "heat75_half", "oversold_add12",
                 "all_half", "all_zero", "all_trim20", "all_trim30", "all_hyst50"):
        m = metrics(simulate(cal, cohorts, crets, rule))
        print(f"{rule:18} CAGR {m['cagr']*100:7.2f}% MDD {m['mdd']*100:7.2f}% "
              f"Sharpe {m['sharpe']:5.2f} vol {m['vol']*100:5.2f}% | "
              f"ΔCAGR {(m['cagr']-base['cagr'])*100:+6.2f}pp "
              f"ΔMDD {(m['mdd']-base['mdd'])*100:+5.2f}pp "
              f"ΔSharpe {m['sharpe']-base['sharpe']:+.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
