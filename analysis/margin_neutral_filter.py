#!/usr/bin/env python3
"""margin_neutral_filter.py — 两融买入强度的 size/vol/行业中性化与过滤检验

2026-12-03 P2：原始 margin_buy_intensity 的负 IC 可能只是“小盘/高波动/行业”
的代理。本脚本逐日横截面回归：
    margin_buy_intensity ~ rank_amount(规模/流动性) + log(atr_pct) + 行业哑变量
取残差（winsorize 1/99%），再比较：
  · 原始 vs 中性化后的 Rank IC
  · 残差 Top10% / Bottom10% / 其余 的 5 日前向收益
  · “剔除残差 Top10%” 相对全市场的 5 日收益差

用法：
  python3 analysis/margin_neutral_filter.py --start 20240101 --end 20261130
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import config  # noqa: E402
from data.stock_industry_mapping import load_stock_industry_mapping  # noqa: E402


def _winsor(s, lo=0.01, hi=0.99):
    a, b = s.quantile(lo), s.quantile(hi)
    return s.clip(a, b)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="20240101")
    ap.add_argument("--end", default="20261130")
    ap.add_argument("--horizon", type=int, default=5)
    args = ap.parse_args(argv)
    path = os.path.join(config.DATA_DIR, "feature_matrix_v5.parquet")
    cols = ["ts_code", "trade_date", "close", "rank_amount", "atr_pct",
            "margin_buy_intensity"]
    df = pd.read_parquet(path, columns=cols,
                         filters=[("trade_date", ">=", args.start),
                                  ("trade_date", "<=", args.end)])
    df = df[(df.atr_pct > 0) & (df.margin_buy_intensity > 0)].copy()
    mapping = load_stock_industry_mapping()
    df["l1"] = df["ts_code"].map(lambda c: (mapping.get(c) or {}).get("l1_name") or "未分类")
    df = df.sort_values(["ts_code", "trade_date"])
    df["fwd"] = df.groupby("ts_code")["close"].shift(-args.horizon) / df["close"] - 1
    df = df.dropna(subset=["fwd"])

    rows = []
    for d, g in df.groupby("trade_date"):
        if len(g) < 200:
            continue
        y = _winsor(g["margin_buy_intensity"])
        size = g["rank_amount"].fillna(g["rank_amount"].median())
        size = (size - size.mean()) / (size.std() or 1)
        vol = np.log(g["atr_pct"].clip(lower=1e-6))
        vol = (vol - vol.mean()) / (vol.std() or 1)
        X = np.column_stack([np.ones(len(g)), size.to_numpy(), vol.to_numpy()])
        dummies = pd.get_dummies(g["l1"], drop_first=True, dtype=float)
        X = np.column_stack([X, dummies.to_numpy()])
        beta, *_ = np.linalg.lstsq(X, y.to_numpy(), rcond=None)
        resid = y.to_numpy() - X @ beta
        q_hi, q_lo = np.quantile(resid, [0.9, 0.1])
        rows.append({
            "date": d,
            "ic_raw": g["margin_buy_intensity"].corr(g["fwd"], method="spearman"),
            "ic_neu": pd.Series(resid).corr(g["fwd"].reset_index(drop=True), method="spearman"),
            "top_fwd": g.loc[resid >= q_hi, "fwd"].mean(),
            "bot_fwd": g.loc[resid <= q_lo, "fwd"].mean(),
            "rest_fwd": g.loc[(resid > q_lo) & (resid < q_hi), "fwd"].mean(),
            "all_fwd": g["fwd"].mean(),
        })
    r = pd.DataFrame(rows).dropna()
    print(f"样本 {len(r)} 日 · {r.date.min()} → {r.date.max()}")
    for col in ("ic_raw", "ic_neu"):
        m, s = r[col].mean(), r[col].std()
        print(f"{col:8} IC={m:+.4f} · ICIR={m/s if s else float('nan'):+.3f} · "
              f"t={m/(s/np.sqrt(len(r))) if s else float('nan'):+.1f}")
    print(f"5日前向收益（日均）：Top10%={r.top_fwd.mean()*100:+.3f}% · "
          f"Bottom10%={r.bot_fwd.mean()*100:+.3f}% · "
          f"其余={r.rest_fwd.mean()*100:+.3f}% · 全市场={r.all_fwd.mean()*100:+.3f}%")
    print(f"Top-Bottom={((r.top_fwd-r.bot_fwd).mean())*100:+.3f}% · "
          f"Top 胜率(相对全市场)={(r.top_fwd < r.all_fwd).mean():.0%} 下跌")
    print(f"剔除Top10%后 vs 全市场：{((r.rest_fwd-r.all_fwd).mean())*100:+.4f}%/5日 "
          f"· 改善日占比 {((r.rest_fwd > r.all_fwd).mean()):.0%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
