#!/usr/bin/env python3
"""backfill_margin_history.py — 两融历史回补（Tushare margin_detail）

2026-12-03 新增。现有 margin_cache 只从 2026-06 开始（77 个交易日），
不足以做 walk-forward / 特征验证；Tushare 实测 2025-01 仍有 ~4000 行。
逐交易日拉取并整日替换，写入 rzye/rzmre/rqye。

用法：
  python3 data/backfill_margin_history.py --start 20240101 --end 20260611
  python3 data/backfill_margin_history.py --start 20240101 --dry-run
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
import time
from datetime import datetime

ROOT = __import__("os").path.dirname(__import__("os").path.dirname(
    __import__("os").path.abspath(__file__)))
sys.path.insert(0, ROOT)
import config  # noqa: E402
import tushare as ts  # noqa: E402

MIN_ROWS = 4000


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="20240101")
    ap.add_argument("--end", default=datetime.now().strftime("%Y%m%d"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    pro = ts.pro_api(config.TUSHARE_TOKEN)
    cal = pro.trade_cal(exchange="SSE", start_date=args.start,
                        end_date=args.end, is_open="1")
    dates = sorted(str(x) for x in cal["cal_date"].tolist())
    print(f"目标 {len(dates)} 个交易日: {dates[0]} → {dates[-1]}")

    conn = sqlite3.connect(config.DB_PATH)
    conn.execute("""CREATE TABLE IF NOT EXISTS margin_cache (
        trade_date TEXT NOT NULL, ts_code TEXT NOT NULL,
        rzye REAL, rzmre REAL, rqye REAL, PRIMARY KEY (trade_date, ts_code))""")
    cols = {r[1] for r in conn.execute("PRAGMA table_info(margin_cache)")}
    if "rqye" not in cols:
        conn.execute("ALTER TABLE margin_cache ADD COLUMN rqye REAL")
    have = {d: (n, nl) for d, n, nl in conn.execute(
        "SELECT trade_date, COUNT(*), "
        "SUM(CASE WHEN rqye IS NULL THEN 1 ELSE 0 END) "
        "FROM margin_cache WHERE trade_date>=? GROUP BY trade_date",
        (args.start,))}

    todo = [d for d in dates
            if have.get(d, (0, 0))[0] < MIN_ROWS or have.get(d, (0, 0))[1] > 100]
    print(f"需回补 {len(todo)} 天（已有完整 {len(dates) - len(todo)} 天）")
    if args.dry_run:
        print("dry-run: 前 5 天", todo[:5])
        return 0

    done = 0
    t0 = time.time()
    for i, d in enumerate(todo, 1):
        df = None
        for attempt in range(3):
            try:
                df = pro.margin_detail(trade_date=d)
                break
            except Exception as e:  # noqa: BLE001
                if "频率超限" in str(e) and attempt < 2:
                    print(f"[{i}/{len(todo)}] {d} 限频，等待 61s 重试…")
                    time.sleep(61)
                    continue
                print(f"[{i}/{len(todo)}] {d} ERR {type(e).__name__}: {str(e)[:90]}")
                break
        if df is None:
            continue
        if df is None or df.empty:
            print(f"[{i}/{len(todo)}] {d} 无数据（非交易日/未发布）")
            continue
        rows = [(str(r["trade_date"]), str(r["ts_code"]),
                 r.get("rzye"), r.get("rzmre"), r.get("rqye"))
                for _, r in df.iterrows()]
        conn.execute("DELETE FROM margin_cache WHERE trade_date=?", (d,))
        conn.executemany(
            "INSERT OR REPLACE INTO margin_cache "
            "(trade_date, ts_code, rzye, rzmre, rqye) VALUES (?,?,?,?,?)", rows)
        conn.commit()
        done += 1
        if i % 20 == 0 or i == len(todo):
            print(f"[{i}/{len(todo)}] {d} {len(rows)} 行 · "
                  f"累计 {done} 天 · {time.time() - t0:.0f}s")
        time.sleep(0.35)

    total = conn.execute("SELECT COUNT(*), COUNT(DISTINCT trade_date) "
                         "FROM margin_cache").fetchone()
    conn.close()
    print(f"✅ 完成 {done}/{len(todo)} 天；margin_cache 共 {total[0]} 行 / "
          f"{total[1]} 个交易日 · {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
