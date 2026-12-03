#!/usr/bin/env python3
"""strategy_split.py — 趋势轨 / 反转轨 独立快照（不自动合并）

2026-12-03。两条轨道各自出信号；使用场景由用户决定是否同时持有。
- trend: analysis.trend_strategy（momentum+breakout + trend_state）
- reversal: analysis.reversal_strategy（decision card/swing）
"""
from __future__ import annotations

import argparse
import json
import sys
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from analysis.trend_strategy import signal as trend_signal  # noqa: E402
from analysis.reversal_strategy import signal as reversal_signal  # noqa: E402


def snapshot(asof=None) -> dict:
    return {"schema": 1,
            "trend": trend_signal(asof),
            "reversal": reversal_signal(asof),
            "note": "两轨独立；是否在反转信号出现时继续趋势仓由用户决定；系统不自动合并/不自动分配资金。"}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--asof", default=None)
    print(json.dumps(snapshot(ap.parse_args().asof), ensure_ascii=False, indent=1))
