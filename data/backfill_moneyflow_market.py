#!/usr/bin/env python3
"""backfill_moneyflow_market.py — 全市场主力流历史（Tushare moneyflow）

2026-12-03。`moneyflow_cache` 只有 2026-06 起、每日 ~480 只且多为 0，不能用于 P3。
本脚本逐交易日拉 Tushare `moneyflow`（全市场个股），按日汇总：
    main_net_yi = Σ(buy_lg+buy_elg−sell_lg−sell_elg)/1e4（主力净额）
    total_net_yi = Σ net_mf_amount/1e4（全单净额，仅供对照）
    buy_elg_yi / sell_elg_yi / buy_lg_yi / sell_lg_yi
保存 data_storage/moneyflow_market.csv（补到哪天算哪天，可断点续跑）。

频率限制 200 次/分钟 → 每天 1 次，sleep 0.3s，遇限频等 61s 重试。

用法：
  python3 -u data/backfill_moneyflow_market.py --start 20150101 --end 20261203
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import datetime

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import config  # noqa: E402
import tushare as ts  # noqa: E402

OUT = os.path.join(config.DATA_DIR, "moneyflow_market.csv")
COLS = ["trade_date", "main_net_yi", "total_net_yi", "buy_elg_yi",
        "sell_elg_yi", "buy_lg_yi", "sell_lg_yi"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="20150101")
    ap.add_argument("--end", default=datetime.now().strftime("%Y%m%d"))
    ap.add_argument("--sleep", type=float, default=0.30)
    args = ap.parse_args(argv)
    pro = ts.pro_api(config.TUSHARE_TOKEN)
    cal = pro.trade_cal(exchange="SSE", start_date=args.start,
                        end_date=args.end, is_open="1")
    dates = sorted(str(x) for x in cal["cal_date"].tolist())
    old = pd.read_csv(OUT, dtype={"trade_date": str}) if os.path.exists(OUT) else pd.DataFrame(columns=COLS)
    have = set(old.trade_date)
    todo = [d for d in dates if d not in have]
    print(f"目标 {len(dates)} 日，已有 {len(have)}，需补 {len(todo)}", flush=True)

    rows = old.to_dict("records")
    t0 = time.time()
    for i, d in enumerate(todo, 1):
        df = None
        for attempt in range(3):
            try:
                df = pro.moneyflow(trade_date=d)
                break
            except Exception as e:  # noqa: BLE001
                if "频率超限" in str(e) and attempt < 2:
                    print(f"[{i}/{len(todo)}] {d} 限频等待 61s", flush=True)
                    time.sleep(61)
                    continue
                print(f"[{i}/{len(todo)}] {d} ERR {type(e).__name__}: {str(e)[:90]}", flush=True)
                break
        if df is not None and len(df):
            main = (df["buy_lg_amount"] + df["buy_elg_amount"]
                    - df["sell_lg_amount"] - df["sell_elg_amount"]).sum() / 1e4
            rows.append({
                "trade_date": d,
                "main_net_yi": round(main, 2),
                "total_net_yi": round(df["net_mf_amount"].sum() / 1e4, 2),
                "buy_elg_yi": round(df["buy_elg_amount"].sum() / 1e4, 2),
                "sell_elg_yi": round(df["sell_elg_amount"].sum() / 1e4, 2),
                "buy_lg_yi": round(df["buy_lg_amount"].sum() / 1e4, 2),
                "sell_lg_yi": round(df["sell_lg_amount"].sum() / 1e4, 2),
            })
        if i % 20 == 0 or i == len(todo):
            pd.DataFrame(rows).sort_values("trade_date").to_csv(OUT, index=False)
            print(f"[{i}/{len(todo)}] {d} · 累计 {len(rows)} 日 · "
                  f"{time.time()-t0:.0f}s", flush=True)
        time.sleep(args.sleep)
    pd.DataFrame(rows).sort_values("trade_date").to_csv(OUT, index=False)
    print(f"✅ {len(rows)} 日 → {OUT} · {time.time()-t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
