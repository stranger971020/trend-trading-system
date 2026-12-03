#!/usr/bin/env python3
"""margin_feature_ic.py — 两融特征的横截面 IC / 分层检验（2026-12-03 P2）

只读 V5 矩阵。特征已按 T-1 两融对齐（防未来函数）。
输出每个特征：
  · 日均 Rank IC、ICIR、t 值
  · 多空（Top20% - Bottom20%）5 日前向收益
  · 覆盖日期数

用法：
  python3 analysis/margin_feature_ic.py --start 20240101 --end 20261130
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

FEATS = ["margin_balance_change", "margin_buy_intensity", "margin_net_buy",
         "margin_daily_change_pct", "leverage_ratio", "margin_accel"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="20240101")
    ap.add_argument("--end", default="20261130")
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--file", choices=("v4", "v5"), default="v5")
    args = ap.parse_args(argv)
    path = os.path.join(config.DATA_DIR,
                        f"feature_matrix_{args.file}.parquet")
    import pyarrow.parquet as pq
    schema = set(pq.ParquetFile(path).schema.names)
    feats = [f for f in FEATS if f in schema]
    cols = ["ts_code", "trade_date", "close"] + feats
    df = pd.read_parquet(path, columns=cols,
                         filters=[("trade_date", ">=", args.start),
                                  ("trade_date", "<=", args.end)])
    df = df.sort_values(["ts_code", "trade_date"])
    df["fwd"] = df.groupby("ts_code")["close"].shift(-args.horizon) / df["close"] - 1
    df = df.dropna(subset=["fwd"])
    print(f"样本 {len(df):,} 行 · {df.trade_date.nunique()} 日 · "
          f"{df.trade_date.min()} → {df.trade_date.max()}")

    for f in feats:
        sub = df[["trade_date", f, "fwd"]].dropna()
        if sub.empty:
            print(f"\n{f}: 无有效数据"); continue
        # 每日 rank IC
        ics = []
        for _, g in sub.groupby("trade_date"):
            if len(g) < 100:
                continue
            ics.append(g[f].corr(g["fwd"], method="spearman"))
        ics = pd.Series(ics).dropna()
        # 多空：每日按特征分 5 组，Top-Bottom 平均前向收益
        spreads = []
        for _, g in sub.groupby("trade_date"):
            if len(g) < 100:
                continue
            try:
                q = pd.qcut(g[f].rank(method="first"), 5, labels=False)
            except ValueError:
                continue
            spreads.append(g.loc[q == 4, "fwd"].mean() - g.loc[q == 0, "fwd"].mean())
        sp = pd.Series(spreads).dropna()
        ic_mean, ic_std = ics.mean(), ics.std()
        t = ic_mean / (ic_std / np.sqrt(len(ics))) if ic_std else np.nan
        print(f"\n{f}")
        print(f"  IC={ic_mean:+.4f} · ICIR={ic_mean/ic_std if ic_std else float('nan'):+.3f}"
              f" · t={t:+.1f} · n={len(ics)}")
        print(f"  Top-Bottom {args.horizon}日: {sp.mean()*100:+.2f}%"
              f" · 胜率 {(sp > 0).mean():.0%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
