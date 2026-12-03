#!/usr/bin/env python3
"""refresh_broad_inputs.py — 每日补齐全宽基 ETF + 全市场主力流（避免断档）

2026-12-03。P3/拥挤信号依赖三条腿：
  · 88 只全宽基 ETF 份额（T+1）与收盘价
  · 全市场主力流（Tushare moneyflow，大单+超大单净额）
  · 两融（已有 refresh_margin.py）

本脚本每次回看最近 N 个交易日，只补缺失日期（幂等）：
  · fund_share(trade_date=d) 一次拿全市场 ETF 份额 → 过滤 88 只
  · fund_daily(trade_date=d) 一次拿全市场 ETF 行情 → 过滤 88 只
  · moneyflow(trade_date=d) 一次拿全市场个股 → 汇总 main_net_yi

cron：工作日 08:05（补 T-1 份额/主力流）与 18:20（补 T 日价格/主力流）。
严格：最新已完成交易日的 ETF 份额或主力流仍缺 → exit 2（不静默）。
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import time
from datetime import datetime

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import config  # noqa: E402
import tushare as ts  # noqa: E402

DASH_DATA = os.path.expanduser("~/projects/hermes-dashboard/quant_data.json")
MF_CSV = os.path.join(config.DATA_DIR, "moneyflow_market.csv")
MF_COLS = ["trade_date", "main_net_yi", "total_net_yi", "buy_elg_yi",
           "sell_elg_yi", "buy_lg_yi", "sell_lg_yi"]
MIN_SHARE = 60   # 88 只宽基中至少 60 只有份额，视为完整


def broad_codes() -> set[str]:
    d = json.load(open(DASH_DATA, encoding="utf-8"))
    return {c + (".SH" if c.startswith("5") else ".SZ")
            for c in d["etf"]["sh_broad_codes"] + d["etf"]["sz_broad_codes"]}


def upsert_share(conn, d: str, codes: set[str], pro):
    n = conn.execute("SELECT COUNT(DISTINCT ts_code) FROM etf_share "
                     "WHERE trade_date=? AND ts_code IN (%s)"
                     % ",".join("?" * len(codes)), (d, *codes)).fetchone()[0]
    if n >= MIN_SHARE:
        return n
    df = pro.fund_share(trade_date=d)
    if df is None or df.empty:
        return n
    df = df[df.ts_code.isin(codes)]
    conn.executemany(
        "INSERT OR REPLACE INTO etf_share (trade_date, ts_code, name, fd_share) "
        "VALUES (?,?,?,?)",
        [(d, r.ts_code, "", r.fd_share) for r in df.itertuples()])
    conn.commit()
    return len(df)


def upsert_price(conn, d: str, codes: set[str], pro):
    n = conn.execute("SELECT COUNT(DISTINCT ts_code) FROM etf_daily "
                     "WHERE trade_date=? AND ts_code IN (%s)"
                     % ",".join("?" * len(codes)), (d, *codes)).fetchone()[0]
    if n >= MIN_SHARE:
        return n
    df = pro.fund_daily(trade_date=d)
    if df is None or df.empty:
        return n
    df = df[df.ts_code.isin(codes)]
    conn.executemany(
        "INSERT OR REPLACE INTO etf_daily (trade_date, ts_code, open, high, low, "
        "close, pre_close, pct_chg, vol, amount) VALUES (?,?,?,?,?,?,?,?,?,?)",
        [(d, r.ts_code, r.open, r.high, r.low, r.close, r.pre_close,
          r.pct_chg, r.vol, r.amount) for r in df.itertuples()])
    conn.commit()
    return len(df)


def upsert_moneyflow(d: str, pro) -> bool:
    old = pd.read_csv(MF_CSV, dtype={"trade_date": str}) if os.path.exists(MF_CSV) \
        else pd.DataFrame(columns=MF_COLS)
    if d in set(old.trade_date):
        return True
    df = pro.moneyflow(trade_date=d)
    if df is None or df.empty:
        return False
    main = (df.buy_lg_amount + df.buy_elg_amount
            - df.sell_lg_amount - df.sell_elg_amount).sum() / 1e4
    row = {"trade_date": d, "main_net_yi": round(main, 2),
           "total_net_yi": round(df.net_mf_amount.sum() / 1e4, 2),
           "buy_elg_yi": round(df.buy_elg_amount.sum() / 1e4, 2),
           "sell_elg_yi": round(df.sell_elg_amount.sum() / 1e4, 2),
           "buy_lg_yi": round(df.buy_lg_amount.sum() / 1e4, 2),
           "sell_lg_yi": round(df.sell_lg_amount.sum() / 1e4, 2)}
    old = pd.concat([old, pd.DataFrame([row])], ignore_index=True)
    old.sort_values("trade_date").to_csv(MF_CSV, index=False)
    return True


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=10)
    ap.add_argument("--date", default="", help="补指定日（默认最近 N 个交易日）")
    args = ap.parse_args(argv)
    pro = ts.pro_api(config.TUSHARE_TOKEN)
    today = datetime.now().strftime("%Y%m%d")
    cal = pro.trade_cal(exchange="SSE", start_date="20240101",
                        end_date=today, is_open="1")
    dates = sorted(d for d in cal.cal_date.astype(str).tolist() if d <= today)[-args.days:]
    if args.date:
        dates = [args.date]
    codes = broad_codes()
    conn = sqlite3.connect(config.DB_PATH)
    try:
        for d in dates:
            try:
                ns = upsert_share(conn, d, codes, pro)
                np_ = upsert_price(conn, d, codes, pro)
                nm = upsert_moneyflow(d, pro)
                print(f"{d}: share={ns} price={np_} moneyflow={'ok' if nm else '—'}",
                      flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"{d}: ERR {type(e).__name__}: {str(e)[:110]}", flush=True)
            time.sleep(0.35)
    finally:
        conn.close()
    # 严格检查：最近一个已完成交易日（不含今天）必须有份额与主力流
    last_done = [d for d in dates if d < today][-1] if len(dates) > 1 else dates[-1]
    conn = sqlite3.connect(config.DB_PATH)
    ns = conn.execute("SELECT COUNT(DISTINCT ts_code) FROM etf_share WHERE trade_date=?",
                      (last_done,)).fetchone()[0]
    conn.close()
    mf_ok = last_done in set(pd.read_csv(MF_CSV, dtype={"trade_date": str}).trade_date) \
        if os.path.exists(MF_CSV) else False
    print(f"检查 {last_done}: etf_share={ns} moneyflow={'ok' if mf_ok else 'MISSING'}",
          flush=True)
    # 过热复合分（依赖以上数据）
    try:
        import subprocess
        subprocess.run([sys.executable, os.path.join(ROOT, "analysis", "market_overheat_model.py"),
                        "--update"], cwd=ROOT, check=False, timeout=180)
    except Exception as e:  # noqa: BLE001
        print(f"⚠️ 过热复合分更新失败（不阻断）: {e}", flush=True)
    return 0 if (ns >= MIN_SHARE and mf_ok) else 2


if __name__ == "__main__":
    raise SystemExit(main())
