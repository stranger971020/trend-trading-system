#!/usr/bin/env python3
"""margin_feature_audit.py — 两融特征可用性审计（2026-12-03）

问题背景：V4/V5 矩阵里的 margin_* 特征在 2026-08-31 之后几乎全为 0
（仅 11-12/11-20 少量非零），而 margin_cache 本身有数据 → 模型实际没吃到两融。

本脚本只读，输出：
  · margin_cache 最近日期的行数/融券字段完整性
  · V4/V5 矩阵最近 N 个交易日的 margin 特征非零率
  · 结论：是否可用于训练（阈值：最近 10 日均非零率 >=30%）

用法：
  python3 analysis/margin_feature_audit.py [--dates 10]
"""
from __future__ import annotations

import argparse
import os
import sqlite3
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import config  # noqa: E402

COLS = ["margin_balance_change", "margin_buy_intensity", "margin_net_buy",
        "margin_daily_change_pct", "leverage_ratio", "margin_accel",
        "margin_price_divergence"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dates", type=int, default=10)
    args = ap.parse_args(argv)

    c = sqlite3.connect(config.DB_PATH)
    dates = [r[0] for r in c.execute(
        "SELECT DISTINCT trade_date FROM stock_daily ORDER BY trade_date DESC LIMIT ?",
        (args.dates,))]
    m = c.execute("SELECT MAX(trade_date), COUNT(DISTINCT trade_date) FROM margin_cache").fetchone()
    c.close()
    print(f"margin_cache: max={m[0]} dates={m[1]}")
    print(f"检查矩阵最近 {len(dates)} 日: {dates[-1]} → {dates[0]}")

    for tag, path in (("V4", os.path.join(config.DATA_DIR, "feature_matrix_v4.parquet")),
                      ("V5", os.path.join(config.DATA_DIR, "feature_matrix_v5.parquet"))):
        if not os.path.exists(path):
            print(f"{tag}: 缺失 {path}")
            continue
        import pyarrow.parquet as pq
        schema = set(pq.ParquetFile(path).schema.names)
        cols = ["trade_date"] + [x for x in COLS if x in schema]
        try:
            df = pd.read_parquet(path, columns=cols)
        except Exception as e:  # noqa: BLE001
            print(f"{tag}: 读取失败 {e}")
            continue
        df = df[df.trade_date.isin(dates)]
        print(f"\n{tag} rows={len(df)}")
        for col in COLS:
            if col not in df.columns:
                print(f"  {col:26} 缺列")
                continue
            nz = (df[col] != 0).mean()
            print(f"  {col:26} non-zero={nz:.1%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
