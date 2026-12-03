#!/usr/bin/env python3
"""backfill_etf_broad_history.py — 全宽基 ETF 份额/行情历史回补（P3 数据前置）

2026-12-03。P3 交叉验证此前只有 11 只核心池、2026-07 起的数据。
本脚本从 hermes-dashboard/quant_data.json 读取 88 只全宽基代码，
用 Tushare fund_share / fund_daily 回补 2024-01 起的份额与收盘价。

用法：
  python3 data/backfill_etf_broad_history.py --start 20240101 --end 20261203
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import config  # noqa: E402
import tushare as ts  # noqa: E402

DASH_DATA = os.path.expanduser(
    "~/projects/hermes-dashboard/quant_data.json")


def suffix(code: str) -> str:
    return code + (".SH" if code.startswith("5") else ".SZ")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="20240101")
    ap.add_argument("--end", default="20261203")
    ap.add_argument("--sleep", type=float, default=0.35)
    args = ap.parse_args(argv)
    d = json.load(open(DASH_DATA, encoding="utf-8"))
    codes = sorted(set(d["etf"]["sh_broad_codes"] + d["etf"]["sz_broad_codes"]))
    print(f"全宽基 {len(codes)} 只 · 回补 {args.start}~{args.end}")

    pro = ts.pro_api(config.TUSHARE_TOKEN)
    conn = sqlite3.connect(config.DB_PATH)
    try:
        for i, code in enumerate(codes, 1):
            ts_code = suffix(code)
            try:
                sh = pro.fund_share(ts_code=ts_code, start_date=args.start,
                                    end_date=args.end)
                if sh is not None and len(sh):
                    conn.executemany(
                        "INSERT OR REPLACE INTO etf_share "
                        "(trade_date, ts_code, name, fd_share) VALUES (?,?,?,?)",
                        [(str(r.trade_date), ts_code, "", r.fd_share)
                         for r in sh.itertuples()])
                    conn.commit()
                time.sleep(args.sleep)
                px = pro.fund_daily(ts_code=ts_code, start_date=args.start,
                                    end_date=args.end)
                if px is not None and len(px):
                    conn.executemany(
                        "INSERT OR REPLACE INTO etf_daily "
                        "(trade_date, ts_code, open, high, low, close, pre_close, "
                        "pct_chg, vol, amount) VALUES (?,?,?,?,?,?,?,?,?,?)",
                        [(str(r.trade_date), ts_code, r.open, r.high, r.low,
                          r.close, r.pre_close, r.pct_chg, r.vol, r.amount)
                         for r in px.itertuples()])
                    conn.commit()
                print(f"[{i}/{len(codes)}] {ts_code} share={0 if sh is None else len(sh)} "
                      f"px={0 if px is None else len(px)}")
            except Exception as e:  # noqa: BLE001
                print(f"[{i}/{len(codes)}] {ts_code} ERR {type(e).__name__}: {str(e)[:90]}")
            time.sleep(args.sleep)
    finally:
        conn.close()
    c = sqlite3.connect(config.DB_PATH)
    print("etf_share:", c.execute(
        "select count(distinct ts_code),count(distinct trade_date),min(trade_date),max(trade_date) "
        "from etf_share").fetchone())
    print("etf_daily:", c.execute(
        "select count(distinct ts_code),count(distinct trade_date),min(trade_date),max(trade_date) "
        "from etf_daily").fetchone())
    c.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
