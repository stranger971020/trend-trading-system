#!/usr/bin/env python3
"""rebuild_margin_columns.py — 重建 V4/V5 矩阵的 margin_* 列（不改其它特征）

2026-12-03 P2：V4 增量只追加新日期，历史 margin 列冻结在 2026-08-31；
V5 又排除「V4 已有列」→ 两融特征最近 10 日非零率仅 3.3%，模型实际零使用。

本脚本只重算 margin_* 列，流式读写 parquet（逐 row-group，避免整体载入）：
  · 数据源：margin_cache（已回补 2024-01 起 674 个交易日）
  · 口径：融资余额变化率、融资买入强度、净买入、60日杠杆比、加速度
  · **防未来函数**：t 日特征使用 t-1 日两融（T 日数据 T+1 才发布）
  · 2024 年以前的日期没有两融数据 → 保持 0（与原矩阵一致）

用法：
  python3 data/rebuild_margin_columns.py --file v4 --dry-run
  python3 data/rebuild_margin_columns.py --file both
"""
from __future__ import annotations

import argparse
import os
import sqlite3
import sys
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import config  # noqa: E402

V4 = os.path.join(config.DATA_DIR, "feature_matrix_v4.parquet")
V5 = os.path.join(config.DATA_DIR, "feature_matrix_v5.parquet")

COLS = [
    "margin_balance_change",
    "margin_buy_intensity",
    "margin_net_buy",
    "margin_buy_intensity_ratio",
    "margin_price_divergence",
    "margin_daily_change_pct",
    "leverage_ratio",
    "margin_accel",
]


def build_margin_features() -> pd.DataFrame:
    conn = sqlite3.connect(config.DB_PATH)
    m = pd.read_sql_query(
        "SELECT trade_date, ts_code, rzye, rzmre FROM margin_cache "
        "WHERE ts_code NOT LIKE '51%' AND ts_code NOT LIKE '52%' "
        "AND ts_code NOT LIKE '56%' AND ts_code NOT LIKE '58%' "
        "AND ts_code NOT LIKE '92%' ORDER BY ts_code, trade_date", conn)
    cal = sorted(r[0] for r in conn.execute(
        "SELECT DISTINCT trade_date FROM stock_daily"))
    conn.close()
    if m.empty:
        raise SystemExit("margin_cache 为空")
    m["trade_date"] = m["trade_date"].astype(str)
    m["ts_code"] = m["ts_code"].astype(str)
    g = m.groupby("ts_code", sort=False)
    m["margin_balance_change"] = g["rzye"].pct_change(fill_method=None).replace(
        [np.inf, -np.inf], np.nan).fillna(0.0)
    m["margin_buy_intensity"] = (m["rzmre"] / (m["rzye"] + 1e-10) * 100).fillna(0.0)
    m["margin_net_buy"] = g["rzye"].diff().fillna(0.0)
    m["margin_daily_change_pct"] = m["margin_balance_change"] * 100
    m["leverage_ratio"] = (
        m["rzye"] / g["rzye"].transform(
            lambda s: s.rolling(60, min_periods=20).mean())).replace(
        [np.inf, -np.inf], np.nan).fillna(0.0)
    m["margin_accel"] = (
        m["margin_daily_change_pct"]
        - m.groupby("ts_code", sort=False)["margin_daily_change_pct"]
        .transform(lambda s: s.rolling(5, min_periods=2).mean())).fillna(0.0)
    m["margin_buy_intensity_ratio"] = m["margin_buy_intensity"]
    m["margin_price_divergence"] = m["margin_balance_change"]

    # t 日特征 ← t-1 日两融：把 margin 日期映射到日历上的下一个交易日
    nxt = {d: cal[i + 1] for i, d in enumerate(cal[:-1]) if d in cal}
    m["feature_date"] = m["trade_date"].map(nxt)
    m = m.dropna(subset=["feature_date"]).copy()
    m["feature_date"] = m["feature_date"].astype(str)
    out = m[["ts_code", "feature_date"] + COLS].rename(
        columns={"feature_date": "trade_date"})
    print(f"两融特征: {len(out)} 行 · {out.trade_date.min()} → {out.trade_date.max()}")
    return out


def rebuild(path: str, feat: pd.DataFrame, batch_size: int,
            limit_batches: int = 0) -> None:
    pf = pq.ParquetFile(path)
    schema = pf.schema_arrow
    names = schema.names
    idx = {c: names.index(c) for c in COLS if c in names}
    missing = [c for c in COLS if c not in names]
    print(f"{os.path.basename(path)}: {pf.metadata.num_rows:,} 行 / "
          f"{pf.num_row_groups} row-groups；更新 {len(idx)} 列"
          + (f"；缺列 {missing}" if missing else ""))
    tmp = path + ".new"
    writer = pq.ParquetWriter(tmp, schema, compression="snappy")
    feat_idx = feat.set_index(["ts_code", "trade_date"])
    t0 = time.time()
    rows = 0
    for bi, batch in enumerate(pf.iter_batches(batch_size=batch_size)):
        if limit_batches and bi >= limit_batches:
            break
        keys = pd.DataFrame({
            "ts_code": batch.column(names.index("ts_code")).to_pandas(),
            "trade_date": batch.column(names.index("trade_date")).to_pandas(),
        })
        # 保持行序：merge 后按 _ord 还原
        keys["_ord"] = np.arange(len(keys))
        joined = keys.merge(feat, on=["ts_code", "trade_date"], how="left")
        joined = joined.sort_values("_ord")
        for col, ci in idx.items():
            vals = joined[col].to_numpy(dtype="float64", na_value=0.0)
            batch = batch.set_column(
                ci, schema.field(ci), pa.array(vals, type=pa.float64()))
        writer.write_batch(batch)
        rows += batch.num_rows
        if (bi + 1) % 10 == 0:
            print(f"  {rows:,} 行 · {time.time() - t0:.0f}s")
    writer.close()
    print(f"  写出 {rows:,} 行 → {tmp} ({os.path.getsize(tmp)/1e9:.1f} GB)")
    return tmp


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", choices=("v4", "v5", "both"), default="v4")
    ap.add_argument("--batch-size", type=int, default=100_000)
    ap.add_argument("--limit-batches", type=int, default=0,
                    help="调试用：只处理前 N 个 batch")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-replace", action="store_true")
    args = ap.parse_args(argv)

    feat = build_margin_features()
    targets = {"v4": [V4], "v5": [V5], "both": [V4, V5]}[args.file]
    for path in targets:
        tmp = rebuild(path, feat, args.batch_size, args.limit_batches)
        if args.dry_run or args.no_replace:
            print(f"dry-run/no-replace: 保留 {tmp}，不替换 {path}")
            continue
        os.replace(tmp, path)
        print(f"✅ 已替换 {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
