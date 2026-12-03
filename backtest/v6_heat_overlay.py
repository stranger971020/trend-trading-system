#!/usr/bin/env python3
"""v6_heat_overlay.py — V6 组合层「过热/过冷」仓位 overlay 回测

2026-12-03。数据：V6 历史每日选股（v6_final_20260806.json / v6_prod_20260802.json）
+ 过热复合分 market_heat.csv + 两融余额分位。

方法（非重叠 5 日 cohort，避免前向窗口重叠）：
  · 每 5 个有交易的日期取一个 cohort，等权持有 5 日（用 d5_ret_pct）；
  · 基线 exposure=1；
  · overlay：heat≥80 → exposure 0.5（或 0）；65-80 → 0.8；
  · 过冷（余额分位≤10）不加仓、不减仓（exposure 不变）。
比较 CAGR、最大回撤、Sharpe、胜率、平均 5 日收益、换手（exposure 变化）。

用法：
  python3 backtest/v6_heat_overlay.py --trades backtest/v6_final_20260806.json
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
from analysis.market_heat_store import latest  # noqa: E402


def load_cohorts(path: str, step: int = 5) -> pd.DataFrame:
    d = json.load(open(path))
    tr = pd.DataFrame(d["daily_trades"])
    tr = tr.dropna(subset=["d5_ret_pct"])
    g = tr.groupby("trade_date").agg(
        d5=("d5_ret_pct", "mean"), t1=("t1_ret_pct", "mean"), n=("ts_code", "size"))
    g = g.sort_index()
    g = g.iloc[::step]
    return g


def heat_at(date: str) -> dict:
    return latest(date) or {}


def metrics(rets: np.ndarray, step: int = 5) -> dict:
    rets = np.asarray(rets, dtype=float)
    if len(rets) == 0:
        return {}
    eq = np.cumprod(1 + rets)
    years = len(rets) * step / 252
    cagr = eq[-1] ** (1 / years) - 1 if years > 0 else np.nan
    peak = np.maximum.accumulate(eq)
    mdd = float((eq / peak - 1).min())
    sharpe = rets.mean() / rets.std() * np.sqrt(252 / step) if rets.std() else np.nan
    return {"n": len(rets), "cagr": cagr, "mdd": mdd, "sharpe": sharpe,
            "win": float((rets > 0).mean()), "avg": float(rets.mean())}


def run(df: pd.DataFrame, rule: str) -> tuple[dict, np.ndarray]:
    rets, exps = [], []
    for date, r in df.iterrows():
        h = heat_at(date)
        heat = float(h.get("heat") or 0)
        pct = float(h.get("p_margin_level") or 100)
        exp = 1.0
        if rule == "heat80_half":
            if heat >= 80:
                exp = 0.5
            elif heat >= 65:
                exp = 0.8
        elif rule == "heat80_zero":
            if heat >= 80:
                exp = 0.0
            elif heat >= 65:
                exp = 0.8
        elif rule == "heat75_half":
            if heat >= 75:
                exp = 0.5
        elif rule == "oversold_add12":
            if pct <= 10:
                exp = 1.2
        elif rule == "oversold_add15":
            if pct <= 10:
                exp = 1.5
        elif rule == "heat80_half_oversold":
            if pct <= 10:
                exp = 1.0          # 过冷不额外减仓
            elif heat >= 80:
                exp = 0.5
            elif heat >= 65:
                exp = 0.8
        rets.append(float(r.d5) / 100 * exp)
        exps.append(exp)
    return metrics(rets), np.array(rets), np.array(exps)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trades", default="backtest/v6_final_20260806.json")
    ap.add_argument("--step", type=int, default=5)
    args = ap.parse_args(argv)
    df = load_cohorts(args.trades, args.step)
    print(f"{args.trades}: {len(df)} 个非重叠 cohort · {df.index.min()} ~ {df.index.max()}")
    base, brets, _ = run(df, "base")
    print("\n基线:", {k: round(v, 4) if isinstance(v, float) else v for k, v in base.items()})
    for rule in ("heat80_half", "heat80_zero", "heat75_half",
                 "oversold_add12", "oversold_add15", "heat80_half_oversold"):
        m, rets, exps = run(df, rule)
        print(f"{rule:20}", {k: round(v, 4) if isinstance(v, float) else v for k, v in m.items()},
              f"· 平均仓位 {exps.mean():.2f} · 减仓期数 {(exps < 1).sum()}")
        print(f"   相对基线 年化差 {(m['cagr']-base['cagr'])*100:+.2f}pp · "
              f"回撤差 {(m['mdd']-base['mdd'])*100:+.2f}pp · "
              f"Sharpe差 {m['sharpe']-base['sharpe']:+.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
