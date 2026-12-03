#!/usr/bin/env python3
"""v6_staged_derisk.py — 过热时对「已有持仓」分批减仓的组合回测

2026-12-03。回答：过热时已有持仓减多少、按什么节奏减。
- 组合：V6 每日选股，5 个 5 日 sleeve，每 sleeve 20%。
- 触发：heat 从 <80 上穿 ≥80 时，对**当时已有的 sleeve**启动减仓；
  新进 sleeve 不受这次减仓影响；heat<65 后可重新武装（再次上穿才触发）。
- 幅度/节奏：总减仓 20%/30%/50%，分 1/3/5 个交易日线性执行。
- 变体：减完永久保持 vs heat<65 后按同样节奏补回。
- 逐日收盘净值，未计成本。

用法：
  python3 backtest/v6_staged_derisk.py --trades backtest/v6_final_20260806.json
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
SLEEVE = 0.2


def load_trades(path):
    tr = pd.DataFrame(json.load(open(path))["daily_trades"])
    return tr.dropna(subset=["trade_date", "ts_code"])


def price_panel(tr):
    codes = sorted(tr.ts_code.unique())
    c = sqlite3.connect(config.DB_PATH)
    px = pd.read_sql_query(
        "SELECT trade_date, ts_code, close FROM stock_daily WHERE ts_code IN (%s)"
        % ",".join("?" * len(codes)), c, params=codes)
    c.close()
    px = px.drop_duplicates(["trade_date", "ts_code"])
    return px.pivot(index="trade_date", columns="ts_code", values="close").sort_index()


def cohort_returns(p, cohorts, cal):
    idx = {d: i for i, d in enumerate(cal)}
    out = {}
    for entry, codes in cohorts.items():
        if entry not in idx:
            continue
        rets = {}
        for day in cal[idx[entry] + 1: idx[entry] + 1 + HOLD]:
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


def index_breakdown() -> dict:
    c = sqlite3.connect(config.DB_PATH)
    df = pd.read_sql_query(
        "SELECT trade_date, close FROM sw_index_daily WHERE ts_code='000300.SH' "
        "ORDER BY trade_date", c)
    c.close()
    df["ma20"] = df.close.rolling(20).mean()
    df["ret5"] = df.close.pct_change(5)
    return {r.trade_date: (r.close < r.ma20 or (pd.notna(r.ret5) and r.ret5 < 0))
            for r in df.itertuples()}


def simulate(cal, cohorts, crets, trim_frac=0.0, trim_days=1, restore=False,
             trigger_mode="heat"):
    idx = {d: i for i, d in enumerate(cal)}
    sleeves = []          # dict entry, exp, base, trim_left, step
    nav = [1.0]
    armed = True
    for day in cal:
        # 每日收益（用当日开盘前/前收后的 exposure）
        sleeves = [s for s in sleeves if idx[day] - idx[s["entry"]] <= HOLD]
        weights = [SLEEVE * s["exp"] for s in sleeves]
        tot = sum(weights)
        scale = 1 / tot if tot > 1 else 1
        r = 0.0
        for s, w in zip(sleeves, weights):
            ret = crets.get(s["entry"], {}).get(day)
            if ret is not None:
                r += w * scale * ret
        nav.append(nav[-1] * (1 + r))
        # 收盘后：执行已有 sleeve 的减仓/补回
        for s in sleeves:
            if s.get("trim_left", 0) > 0:
                delta = s["base"] * trim_frac / max(1, trim_days)
                s["exp"] = max(0.0, s["exp"] - delta)
                s["trim_left"] -= 1
            elif restore and s["exp"] < s["base"]:
                s["exp"] = min(s["base"], s["exp"] + s["base"] * trim_frac / max(1, trim_days))
        h = latest(day) or {}
        heat = float(h.get("heat") or 0)
        if heat < 65:
            armed = True
        _trig = heat >= 80
        if trigger_mode == "breakdown":
            _trig = _trig and BREAKDOWN.get(day, False)
        elif trigger_mode == "narrow":
            _trig = (_trig and float(h.get("p_breadth") or 100) < 70
                     and float(h.get("p_etf5") or 100) < 30)
        elif trigger_mode == "breadth":
            _trig = _trig and float(h.get("p_breadth") or 100) < 70
        if trim_frac > 0 and _trig and armed:
            for s in sleeves:
                s["trim_left"] = trim_days
            armed = False
        # 新进 sleeve（不参与本次减仓）
        if day in cohorts:
            sleeves.append({"entry": day, "exp": 1.0, "base": 1.0,
                            "trim_left": 0})
    return np.array(nav[1:])


def metrics(nav):
    rets = nav[1:] / nav[:-1] - 1
    years = len(rets) / 252
    return {"cagr": nav[-1] ** (1 / years) - 1 if years else np.nan,
            "mdd": float((nav / np.maximum.accumulate(nav) - 1).min()),
            "sharpe": rets.mean() / rets.std() * np.sqrt(252) if rets.std() else np.nan,
            "vol": rets.std() * np.sqrt(252)}


BREAKDOWN = {}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--trades", default="backtest/v6_final_20260806.json")
    ap.add_argument("--trigger", choices=("heat", "breakdown", "narrow", "breadth"), default="heat")
    args = ap.parse_args(argv)
    tr = load_trades(args.trades)
    p = price_panel(tr)
    cal = [d for d in p.index if tr.trade_date.min() <= d <= tr.trade_date.max()]
    cohorts = {d: list(g.ts_code) for d, g in tr.groupby("trade_date")}
    crets = cohort_returns(p, cohorts, cal)
    print(f"{args.trades}: {len(tr)} 笔 / {len(cal)} 日")
    global BREAKDOWN
    BREAKDOWN = index_breakdown()
    base = metrics(simulate(cal, cohorts, crets, 0, 1, False, args.trigger))
    print(f"{'基线':18} CAGR {base['cagr']*100:7.2f}% MDD {base['mdd']*100:7.2f}% "
          f"Sharpe {base['sharpe']:5.2f}")
    for frac in (0.2, 0.3, 0.5):
        for days in (1, 3, 5):
            for restore in (False, True):
                m = metrics(simulate(cal, cohorts, crets, frac, days, restore, args.trigger))
                tag = f"{int(frac*100)}%/{days}日/{'补' if restore else '永久'}"
                print(f"{tag:18} CAGR {m['cagr']*100:7.2f}% MDD {m['mdd']*100:7.2f}% "
                      f"Sharpe {m['sharpe']:5.2f} | ΔCAGR {(m['cagr']-base['cagr'])*100:+6.2f}pp "
                      f"ΔMDD {(m['mdd']-base['mdd'])*100:+5.2f}pp")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
