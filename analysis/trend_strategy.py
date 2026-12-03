#!/usr/bin/env python3
"""trend_strategy.py — 独立趋势轨（momentum + breakout，不含 reversion）

2026-12-03。只做趋势方向，不碰反转候选：
- 模型：data_storage/lgb_models/v6_momentum_*.pkl / v6_breakout_*.pkl
- 特征：analysis.strategy_feature_masker.get_engine_features
- 过滤：trend_state 必须 UP_STRONG/UP_EARLY（RANGE 只观察）；wave tone up/early 加分。
- 输出候选 + 建议 exposure；不自动与反转轨合并。
"""
from __future__ import annotations

import glob
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import config  # noqa: E402
from analysis.strategy_feature_masker import get_engine_features  # noqa: E402

MATRIX = os.path.join(config.DATA_DIR, "feature_matrix_v5.parquet")
MODEL_DIR = os.path.join(config.DATA_DIR, "lgb_models")
CAP_LO, CAP_HI = 1e6, 5e6   # total_mv 万元，100-500 亿


def _latest_model(engine: str):
    files = sorted(glob.glob(os.path.join(MODEL_DIR, f"v6_{engine}_*.pkl")))
    return files[-1] if files else None


def _names():
    try:
        from data.stock_industry_mapping import load_stock_industry_mapping
        m = load_stock_industry_mapping()
        return {k: v.get("stock_name") or k for k, v in m.items()}
    except Exception:  # noqa: BLE001
        return {}


def build_candidates(asof: str, top_n: int = 10) -> tuple[list[dict], str | None]:
    import pickle
    models = {}
    for eng in ("momentum", "breakout"):
        p = _latest_model(eng)
        if not p:
            return [], f"缺 {eng} 模型"
        with open(p, "rb") as f:
            models[eng] = pickle.load(f)
    schema = set(pq.ParquetFile(MATRIX).schema_arrow.names)
    feats = {eng: [c for c in get_engine_features(eng) if c in schema]
             for eng in models}
    cols = ["ts_code", "trade_date", "total_mv"]
    for v in feats.values():
        cols += [c for c in v if c not in cols]
    try:
        tbl = pq.read_table(MATRIX, columns=cols,
                            filters=[("trade_date", "==", str(asof))])
        df = tbl.to_pandas()
    except Exception as e:  # noqa: BLE001
        return [], f"读取特征失败: {type(e).__name__}: {str(e)[:80]}"
    if df.empty:
        return [], f"无 {asof} 特征行"
    # total_mv 在最新特征行可能全 0，用 mktcap_cache 兜底
    cap = pd.read_csv(os.path.join(config.DATA_DIR, "mktcap_cache.csv"),
                      dtype={"trade_date": str})
    cap = cap[cap.trade_date == str(asof)][["ts_code", "total_mv"]]
    if not cap.empty:
        df = df.drop(columns=[c for c in ("total_mv",) if c in df],
                     errors="ignore").merge(cap, on="ts_code", how="left")
        df = df[(df.total_mv >= CAP_LO) & (df.total_mv <= CAP_HI)].copy()
    elif "total_mv" in df and df.total_mv.gt(0).any():
        df = df[(df.total_mv >= CAP_LO) & (df.total_mv <= CAP_HI)].copy()
    if df.empty:
        return [], "100-500亿池为空"
    for eng, model in models.items():
        f = [c for c in feats[eng] if c in df.columns]
        if not f:
            return [], f"{eng} 特征列缺失"
        try:
            df[f"p_{eng}"] = model.predict_proba(df[f].fillna(0).astype("float32"))[:, -1]
        except Exception as e:  # noqa: BLE001
            return [], f"{eng} 预测失败: {type(e).__name__}: {str(e)[:80]}"
    df["trend_score"] = 0.6 * df.p_momentum + 0.4 * df.p_breakout
    names = _names()
    out = []
    for r in df.nlargest(top_n, "trend_score").itertuples():
        out.append({"code": r.ts_code, "name": names.get(r.ts_code, r.ts_code),
                    "score": round(float(r.trend_score), 4),
                    "momentum": round(float(r.p_momentum), 4),
                    "breakout": round(float(r.p_breakout), 4)})
    return out, None


def signal(asof: str | None = None) -> dict:
    from analysis.trend_state import current as trend_current
    st = trend_current(asof or None)
    ts = st.get("trend_state", "RANGE")
    asof = asof or st.get("trade_date")
    if ts in ("UP_STRONG", "UP_EARLY"):
        action = "LONG" if ts == "UP_STRONG" else "LONG_EARLY"
        exposure = 1.0 if ts == "UP_STRONG" else 0.75
    elif ts == "RANGE":
        action, exposure = "WATCH", 0.3
    else:
        return {"track": "trend", "asof": asof, "state": ts,
                "action": "FLAT", "exposure": 0.0,
                "note": "趋势轨不做多", "candidates": [],
                "independent": True, "error": None}
    cands, err = build_candidates(asof, 10)
    if err:
        return {"track": "trend", "asof": asof, "state": ts,
                "action": "DATA_INSUFFICIENT", "exposure": 0.0,
                "note": err, "candidates": [], "independent": True,
                "error": err}
    return {"track": "trend", "asof": asof, "state": ts,
            "action": action, "exposure": exposure,
            "note": f"{ts}：momentum+breakout Top10", "candidates": cands,
            "independent": True, "error": None}


if __name__ == "__main__":
    import argparse, json
    ap = argparse.ArgumentParser()
    ap.add_argument("--asof", default="20261202")
    print(json.dumps(signal(ap.parse_args().asof), ensure_ascii=False, indent=1))
