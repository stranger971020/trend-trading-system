#!/usr/bin/env python3
"""margin_market_store.py — 市场级两融汇总的唯一读写入口（2026-12-03）

数据源优先级：
  1. data_storage/margin_market.csv（Tushare `margin` 交易所汇总，2015 起，
     含 rzye/rzmre/rzche/rqye；市场级口径，含 BSE）
  2. 回退 margin_cache 逐股聚合
所有看板/V6/盘前卡的市场级两融都走这里，避免「逐股聚合 vs 交易所汇总」
两套口径导致 z/分位跨阈值不一致。
"""
from __future__ import annotations

import os
import sqlite3

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV = os.path.join(ROOT, "data_storage", "margin_market.csv")


def load_market(days: int | None = None) -> pd.DataFrame:
    """返回 trade_date, rzye, rqye, rzmre（元），按日期升序。"""
    if os.path.exists(CSV):
        df = pd.read_csv(CSV, dtype={"trade_date": str})
        cols = [c for c in ("trade_date", "rzye", "rzmre", "rqye") if c in df]
        df = df[cols].dropna(subset=["trade_date"]).sort_values("trade_date")
        if days:
            df = df.tail(days)
        return df.reset_index(drop=True)
    import config  # noqa: E402
    c = sqlite3.connect(config.DB_PATH)
    try:
        df = pd.read_sql_query(
            "SELECT trade_date, SUM(rzye) rzye, SUM(rzmre) rzmre, "
            "SUM(COALESCE(rqye,0)) rqye FROM margin_cache "
            "GROUP BY trade_date HAVING COUNT(*)>=800 ORDER BY trade_date", c)
    finally:
        c.close()
    if days:
        df = df.tail(days)
    return df.reset_index(drop=True)


def upsert_day(trade_date: str, rzye: float, rqye: float, rzmre: float,
               rzche: float | None = None) -> None:
    """把某日的市场汇总写入 CSV（幂等）。用于 T+1 早间刷新。"""
    row = {"trade_date": str(trade_date), "rzye": rzye, "rzmre": rzmre,
           "rzche": rzche, "rqye": rqye, "rzrqye": (rzye or 0) + (rqye or 0)}
    df = pd.read_csv(CSV, dtype={"trade_date": str}) if os.path.exists(CSV) \
        else pd.DataFrame(columns=list(row))
    df = df[df["trade_date"] != str(trade_date)]
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    df = df.sort_values("trade_date")
    df.to_csv(CSV, index=False)


def upsert_from_db(conn, trade_date: str) -> bool:
    r = conn.execute(
        "SELECT SUM(rzye), SUM(rzmre), SUM(COALESCE(rqye,0)), COUNT(*) "
        "FROM margin_cache WHERE trade_date=?", (trade_date,)).fetchone()
    if not r or (r[3] or 0) < 4000:
        return False
    upsert_day(trade_date, r[0] or 0, r[2] or 0, r[1] or 0)
    return True
