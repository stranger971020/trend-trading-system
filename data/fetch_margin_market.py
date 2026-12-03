#!/usr/bin/env python3
"""fetch_margin_market.py — Tushare margin 市场汇总（2015 起，供极端预警分析）

pro.margin 单次最多返回 4000 行（约 1300 个交易日×3 交易所），按 2 年分段抓取，
按 trade_date 汇总 SSE+SZSE+BSE，保存 data_storage/margin_market.csv。

用法：
  python3 data/fetch_margin_market.py --start 20150101 --end 20261203
"""
from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import config  # noqa: E402
import tushare as ts  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="20150101")
    ap.add_argument("--end", default=datetime.now().strftime("%Y%m%d"))
    args = ap.parse_args(argv)
    pro = ts.pro_api(config.TUSHARE_TOKEN)
    start, end = args.start, args.end
    dfs = []
    while start <= end:
        y = int(start[:4])
        chunk_end = f"{y + 1}1231"
        if chunk_end > end:
            chunk_end = end
        df = pro.margin(start_date=start, end_date=chunk_end)
        print(f"{start}~{chunk_end}: {0 if df is None else len(df)}")
        if df is not None and len(df):
            dfs.append(df)
        start = f"{y + 2}0101"
    if not dfs:
        print("无数据")
        return 1
    m = pd.concat(dfs, ignore_index=True)
    m = m.groupby("trade_date", as_index=False).agg(
        rzye=("rzye", "sum"), rzmre=("rzmre", "sum"),
        rzche=("rzche", "sum"), rqye=("rqye", "sum"),
        rzrqye=("rzrqye", "sum"))
    m = m.sort_values("trade_date")
    out = os.path.join(config.DATA_DIR, "margin_market.csv")
    m.to_csv(out, index=False)
    print(f"✅ {len(m)} 日 → {out} ({m.trade_date.min()} ~ {m.trade_date.max()})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
