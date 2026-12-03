#!/usr/bin/env python3
"""v6_heat_overlay_sweep.py — 不同持有期/步长的 V6 过热 overlay 检验

2026-12-03。原回测固定 5 日 cohort；本脚本用 stock_daily 重算 1/2/3/5/10/20
个交易日的前向收益，按「步长=持有期」做非重叠 cohort，比较基线 vs overlay。

用法：
  python3 backtest/v6_heat_overlay_sweep.py --trades backtest/v6_final_20260806.json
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

HORIZONS = (1, 2, 3, 5, 10, 20)


def load_trades(path: str) -> pd.DataFrame:
    d = json.load(open(path))
    tr = pd.DataFrame(d["daily_trades"])
    return tr.dropna(subset=["trade_date", "ts_code"])


def fwd_by_horizon(tr: pd.DataFrame) -> pd.DataFrame:
    codes = sorted(tr.ts_code.unique())
    c = sqlite3.connect(config.DB_PATH)
    px = pd.read_sql_query(
        "SELECT trade_date, ts_code, close FROM stock_daily WHERE ts_code IN (%s)"
        % ",".join("?" * len(codes)), c, params=codes)
    c.close()
    px = px.drop_duplicates(["trade_date", "ts_code"]).sort_values(["ts_code", "trade_date"])
    # 每只股票的日期/收盘序列
    series = {}
    for code, g in px.groupby("ts_code"):
        series[code] = (g.trade_date.tolist(), g.close.astype(float).tolist())
    for h in HORIZONS:
        vals = []
        for r in tr.itertuples():
            ds, cs = series.get(r.ts_code, ([], []))
            try:
                i = ds.index(str(r.trade_date))
            except ValueError:
                vals.append(np.nan); continue
            vals.append(cs[i + h] / cs[i] - 1 if i + h < len(cs) else np.nan)
        tr[f"r{h}"] = vals
    return tr


def metrics(rets: np.ndarray, step: int) -> dict:
    rets = np.asarray(rets, dtype=float)
    if len(rets) == 0:
        return {}
    eq = np.cumprod(1 + rets)
    years = len(rets) * step / 252
    cagr = eq[-1] ** (1 / years) - 1 if years > 0 else np.nan
    mdd = float((eq / np.maximum.accumulate(eq) - 1).min())
    sharpe = rets.mean() / rets.std() * np.sqrt(252 / step) if rets.std() else np.nan
    return {"n": len(rets), "cagr": cagr, "mdd": mdd, "sharpe": sharpe,
            "win": float((rets > 0).mean()), "avg": float(rets.mean())}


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


def run_horizon(tr: pd.DataFrame, h: int):
    g = tr.dropna(subset=[f"r{h}"]).groupby("trade_date")[f"r{h}"].mean().sort_index()
    g = g.iloc[::h]   # 步长=持有期，非重叠
    print(f"\n===== 持有/步长 {h} 日 · {len(g)} 个 cohort · {g.index.min()} ~ {g.index.max()}")
    base = metrics(g.values, h)
    print(f"{'base':18} n={base['n']:3d} CAGR {base['cagr']*100:7.2f}% "
          f"MDD {base['mdd']*100:7.2f}% Sharpe {base['sharpe']:5.2f}")
    for rule in ("heat80_half", "heat80_zero", "heat75_half", "oversold_add12"):
        rets = np.array([r * exposure(d, rule) for d, r in g.items()])
        m = metrics(rets, h)
        print(f"{rule:18} n={m['n']:3d} CAGR {m['cagr']*100:7.2f}% "
              f"MDD {m['mdd']*100:7.2f}% Sharpe {m['sharpe']:5.2f} | "
              f"ΔCAGR {(m['cagr']-base['cagr'])*100:+6.2f}pp "
              f"ΔMDD {(m['mdd']-base['mdd'])*100:+5.2f}pp")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trades", default="backtest/v6_final_20260806.json")
    args = ap.parse_args(argv)
    tr = load_trades(args.trades)
    tr = fwd_by_horizon(tr)
    print(f"{args.trades}: {len(tr)} 笔交易 · {tr.trade_date.nunique()} 个交易日")
    for h in HORIZONS:
        run_horizon(tr, h)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
