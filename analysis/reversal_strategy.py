#!/usr/bin/env python3
"""reversal_strategy.py — 独立反转轨（reversion / decision card）"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

ACTIVE = ("过冷/恐慌", "下跌趋势", "震荡/轮动")


def signal(asof: str | None = None) -> dict:
    from analysis.decision_card import decision_card
    try:
        c = decision_card(asof)
    except Exception as e:  # noqa: BLE001
        # 回退到最新 V6 日报里的 decision_card（不重新计算）
        import glob, json, os
        files = sorted(glob.glob(os.path.join(
            ROOT, "reports", "v6_daily", "v6_daily_*.json")))
        c = {}
        if files:
            try:
                d = json.load(open(files[-1], encoding="utf-8"))
                c = d.get("decision_card") or {}
            except Exception:
                c = {}
        if not c:
            return {"track": "reversal", "asof": asof, "action": "DATA_INSUFFICIENT",
                    "regime": None, "note": f"{type(e).__name__}: {str(e)[:80]}",
                    "candidates": [], "independent": True, "error": str(e)[:120]}
    reg = c.get("regime") or "—"
    active = reg in ACTIVE
    return {"track": "reversal", "asof": c.get("asof") or asof,
            "regime": reg, "action": "ACTIVE" if active else "WAIT",
            "note": ("反转轨可做（超跌/震荡）" if active else "当前 regime 不做反转"),
            "position_hint": c.get("position"),
            "candidates": [{"code": s.get("ts_code"), "name": s.get("name"),
                            "score": s.get("score"), "p_win": s.get("p_win")}
                           for s in (c.get("stocks") or [])[:10]],
            "independent": True, "error": None}


if __name__ == "__main__":
    import argparse, json
    ap = argparse.ArgumentParser(); ap.add_argument("--asof", default=None)
    print(json.dumps(signal(ap.parse_args().asof), ensure_ascii=False, indent=1))
