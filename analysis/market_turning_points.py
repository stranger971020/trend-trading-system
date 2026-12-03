#!/usr/bin/env python3
"""market_turning_points.py — 用 ZigZag 客观定义大盘阶段顶/底

2026-12-03。先定义“顶/底”，再谈预警，避免用主观事后故事。
- 数据：沪深300 日收盘（sw_index_daily 000300.SH）
- ZigZag 阈值 10%（可调 8/12/15）：从最近一个极值反向走 ≥阈值，确认前一个极值为顶/底。
- 输出顶/底日期、价格、与前后的距离；供事件研究/触发条件搜索。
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


def zigzag(dates, closes, th=0.10):
    pivots = []
    trend = 0
    ext_i, ext_v = 0, closes[0]
    for i in range(1, len(closes)):
        c = closes[i]
        if trend >= 0:
            if c > ext_v:
                ext_i, ext_v = i, c
            elif c <= ext_v * (1 - th):
                pivots.append(("top", dates[ext_i], ext_v))
                trend = -1
                ext_i, ext_v = i, c
        if trend == -1:
            if c < ext_v:
                ext_i, ext_v = i, c
            elif c >= ext_v * (1 + th):
                pivots.append(("bottom", dates[ext_i], ext_v))
                trend = 1
                ext_i, ext_v = i, c
    return pivots


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="20150101")
    ap.add_argument("--end", default="20261203")
    ap.add_argument("--threshold", type=float, default=0.10)
    args = ap.parse_args(argv)
    c = sqlite3.connect(config.DB_PATH)
    df = pd.read_sql_query(
        "SELECT trade_date, close FROM sw_index_daily WHERE ts_code='000300.SH' "
        "AND trade_date BETWEEN ? AND ? ORDER BY trade_date",
        c, params=(args.start, args.end))
    c.close()
    piv = zigzag(df.trade_date.tolist(), df.close.astype(float).tolist(), args.threshold)
    print(f"ZigZag {args.threshold:.0%} · {args.start}~{args.end} · {len(piv)} 个转折")
    for kind, d, v in piv:
        i = df.index[df.trade_date == d][0]
        fwd60 = df.close.iloc[i:i+61]
        dd = (fwd60 / fwd60.cummax() - 1).min() if len(fwd60) else None
        ret60 = fwd60.iloc[-1] / fwd60.iloc[0] - 1 if len(fwd60) else None
        print(f"{kind:6} {d} {v:8.1f} · 未来60日 {ret60*100:+.1f}% · 最大回撤 {dd*100:+.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
