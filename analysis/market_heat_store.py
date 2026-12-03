#!/usr/bin/env python3
"""market_heat_store.py — 过热复合分读取（data_storage/market_heat.csv）"""
from __future__ import annotations

import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV = os.path.join(ROOT, "data_storage", "market_heat.csv")


def latest(asof: str | None = None) -> dict | None:
    if not os.path.exists(CSV):
        return None
    df = pd.read_csv(CSV, dtype={"trade_date": str})
    if asof:
        df = df[df.trade_date <= str(asof)]
    if df.empty:
        return None
    r = df.sort_values("trade_date").iloc[-1].to_dict()
    heat = float(r.get("heat") or 0)
    r["label"] = ("过热观察" if heat >= 80 else "偏热" if heat >= 65
                  else "中性" if heat >= 35 else "偏冷")
    r["note"] = ("≥80 为过热观察：测试期 12 天/6 段，P(20日回撤≥10%) 17% vs 基准2%"
                 if heat >= 80 else "复合分 0-100，等权：仓位/加速/价格/交易/广度/资金")
    return r
