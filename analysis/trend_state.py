#!/usr/bin/env python3
"""trend_state.py — 趋势交易状态（价格趋势 + 资金确认 + 派发/恢复）

2026-12-03。趋势交易视角，不预测顶/底：
  · 价格趋势是主开关；两融/ETF/主力流/热度只做确认、派发风险、恢复确认。
  · 所有输入 trailing；两融 T+1、ETF 份额 T+1，按决策日滞后。
  · 输出 trend_state / flow_confirmation / distribution_risk / recovery_state。
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from datetime import datetime

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import config  # noqa: E402
from analysis.market_regime import compute_adx  # noqa: E402

INDEX = "000300.SH"
CACHE = os.path.join(config.DATA_DIR, "trend_state.parquet")
START = "20160101"


def _price() -> pd.DataFrame:
    c = sqlite3.connect(config.DB_PATH)
    df = pd.read_sql_query(
        "SELECT trade_date, open, high, low, close, vol FROM sw_index_daily "
        "WHERE ts_code=? ORDER BY trade_date", c, params=[INDEX])
    c.close()
    df = df.sort_values("trade_date").reset_index(drop=True)
    close = df.close.astype(float)
    df["ma20"] = close.rolling(20).mean()
    df["ma60"] = close.rolling(60).mean()
    df["ma200"] = close.rolling(200).mean()
    df["ma20_slope5"] = df.ma20 / df.ma20.shift(5) - 1
    df["ret20"] = close / close.shift(20) - 1
    df["ret60"] = close / close.shift(60) - 1
    df["dd250"] = close / close.rolling(250, min_periods=60).max() - 1
    df["rv20"] = close.pct_change().rolling(20).std() * np.sqrt(252)
    df["adx"] = compute_adx(df.high.astype(float), df.low.astype(float), close, 14)
    return df


def _market() -> pd.DataFrame:
    from analysis.regime import build_market
    m = build_market(start=START)
    # build_market 的索引是 trade_date；保留当前阶段判据所需列
    cols = [c for c in ("close", "breadth", "dd250", "ret20", "emo_score",
                        "limit_up", "limit_down") if c in m.columns]
    return m[cols].reset_index().rename(columns={"index": "trade_date"})


def _flow() -> pd.DataFrame:
    from analysis.margin_market_store import load_market
    from analysis.margin_flow_crosscheck import etf_netbuy, mainflow_df
    m = load_market()
    m["margin_chg5"] = m.rzye.pct_change(5) * 100
    m["margin_z5"] = ((m.margin_chg5 - m.margin_chg5.rolling(120, min_periods=60).mean())
                      / m.margin_chg5.rolling(120, min_periods=60).std())
    # 两融 T 日数据 T+1 才发布 → 决策日只能用 T-1
    m["margin_chg5"] = m["margin_chg5"].shift(1)
    m["margin_z5"] = m["margin_z5"].shift(1)
    e = etf_netbuy()
    e["etf5"] = e.etf_netbuy_yi.rolling(5).sum()
    mf = mainflow_df()
    out = m[["trade_date", "margin_chg5", "margin_z5"]].merge(
        e[["trade_date", "etf5", "n_etf"]], on="trade_date", how="outer").merge(
        mf[["trade_date", "main5"]], on="trade_date", how="outer")
    return out.sort_values("trade_date")


def _heat() -> pd.DataFrame:
    p = os.path.join(config.DATA_DIR, "market_heat.csv")
    if not os.path.exists(p):
        return pd.DataFrame(columns=["trade_date", "heat", "p_margin_level",
                                     "p_margin_buy", "p_breadth", "p_etf5"])
    h = pd.read_csv(p, dtype={"trade_date": str})
    keep = [c for c in ("trade_date", "heat", "p_margin_level", "p_margin_buy",
                        "p_breadth", "p_etf5", "p_price_ext", "p_ret20") if c in h]
    h = h[keep].sort_values("trade_date")
    # heat 的 margin 分量是 T+1 才齐；整体滞后一日，避免未来函数
    for c in keep[1:]:
        h[c] = h[c].shift(1)
    return h


def _classify_trend(r) -> str:
    score = int(bool(r.close > r.ma20)) + int(bool(r.ma20 > r.ma60)) + \
            int(bool(r.ma60 > r.ma200)) + int(bool(r.ma20_slope5 > 0))
    if r.limit_down >= 25 or (r.breadth <= 0.20 and r.dd250 <= -0.12):
        return "PANIC"
    if (score == 4 and r.adx >= 25 and r.ret20 > 0.02 and r.dd250 > -0.08):
        return "UP_STRONG"
    if score >= 2 and r.close > r.ma20 and r.ma20_slope5 > 0:
        return "UP_EARLY"
    if score <= 1 and r.close < r.ma20 and r.ma20_slope5 < 0:
        return "DOWN"
    return "RANGE"


def _classify_flow(r) -> tuple[str, int, bool]:
    votes = 0
    usable = True
    for v in (r.get("margin_chg5"), r.get("etf5"), r.get("main5")):
        if v is None or pd.isna(v):
            usable = False
            continue
        if v > 0:
            votes += 1
    label = "CONFIRM" if votes >= 2 else ("MIXED" if votes == 1 else "DIVERGE")
    return label, votes, usable


def _classify_distribution(r, trend: str) -> str:
    if trend not in ("UP_STRONG", "UP_EARLY"):
        return "NONE"
    score = 0
    heat = r.get("heat")
    if (heat is not None and not pd.isna(heat) and heat >= 80) or \
       (r.get("p_margin_level") or 0) >= 85 or (r.get("p_margin_buy") or 0) >= 85:
        score += 1
    if (r.get("p_breadth") or 100) < 70:
        score += 1
    if (r.get("p_etf5") or 100) < 30 or (r.get("main5") is not None and not pd.isna(r.get("main5")) and r.get("main5") < 0):
        score += 1
    return "HIGH" if score >= 2 else ("WATCH" if score == 1 else "NONE")


def _classify_recovery(r, trend: str, prev: str | None) -> str:
    if trend == "PANIC":
        return "CAPITULATION"
    if trend in ("DOWN", "RANGE") and prev in ("CAPITULATION", "PANIC",
                                               "STABILIZING", "RECLAIMED"):
        if r.breadth > 0.30 and r.close > r.ma20:
            return "RECLAIMED" if prev in ("STABILIZING", "RECLAIMED") else "STABILIZING"
    if r.close > r.ma20 and r.ma20_slope5 >= 0 and prev in ("CAPITULATION", "STABILIZING"):
        return "STABILIZING"
    return "NONE"


def build_history(start=START, end=None) -> pd.DataFrame:
    px = _price()
    mk = _market()
    fl = _flow()
    ht = _heat()
    df = px.merge(mk, on="trade_date", how="inner",
                  suffixes=("", "_m")).merge(fl, on="trade_date", how="left").merge(
        ht, on="trade_date", how="left")
    df = df[df.trade_date >= start]
    if end:
        df = df[df.trade_date <= str(end)]
    df = df.sort_values("trade_date").reset_index(drop=True)
    rows = []
    confirmed = "RANGE"
    prev_confirmed = "RANGE"
    raw_streak = 0
    last_raw = None
    dist_conf = "NONE"
    dist_streak = 0
    for r in df.itertuples():
        row = r._asdict()
        raw = _classify_trend(r)
        if raw == "PANIC":
            confirmed = "PANIC"
            raw_streak = 0
            last_raw = raw
        else:
            if raw == last_raw:
                raw_streak += 1
            else:
                last_raw, raw_streak = raw, 1
            if raw_streak >= 2 and raw != confirmed:
                confirmed = raw
        flow, votes, usable = _classify_flow(row)
        dist_raw = _classify_distribution(row, confirmed)
        if dist_raw == "HIGH":
            dist_streak += 1
        else:
            dist_streak = 0
        if dist_raw == "HIGH" and dist_streak >= 2:
            dist_conf = "HIGH"
        elif dist_conf == "HIGH":
            heat = row.get("heat")
            if (heat is not None and not pd.isna(heat) and heat < 65) or \
               (row.get("breadth") or 0) > 0.55:
                dist_conf = "NONE"
        elif dist_raw == "WATCH":
            dist_conf = "WATCH"
        row.update({"trend_raw": raw, "trend_state": confirmed,
                    "flow_confirmation": flow, "flow_votes": votes,
                    "flow_usable": usable,
                    "distribution_risk": dist_conf,
                    "recovery_state": _classify_recovery(r, confirmed, prev_confirmed)})
        rows.append(row)
        prev_confirmed = confirmed
    out = pd.DataFrame(rows)
    return out


def current(asof: str | None = None) -> dict:
    if os.path.exists(CACHE):
        try:
            df = pd.read_parquet(CACHE)
            if asof:
                df = df[df.trade_date <= str(asof)]
            if not df.empty:
                return df.iloc[-1].to_dict()
        except Exception:  # noqa: BLE001
            pass
    df = build_history(START, asof)
    return df.iloc[-1].to_dict() if not df.empty else {}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--asof", default=None)
    ap.add_argument("--history", nargs=2, metavar=("START", "END"))
    ap.add_argument("--check-no-lookahead", action="store_true")
    ap.add_argument("--update", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        # 合成序列：单调涨/跌/横盘/跌停
        class R:
            pass
        cases = []
        for close, ma20, ma60, ma200, slope, adx, ret20, dd, ld, br in (
                (110, 105, 100, 95, 0.01, 30, 0.05, -0.02, 1, 0.6),
                (90, 95, 100, 105, -0.01, 30, -0.05, -0.15, 1, 0.4),
                (100, 100, 100, 100, 0.0, 15, 0.0, -0.05, 1, 0.5),
                (90, 95, 100, 105, -0.01, 30, -0.05, -0.15, 30, 0.1)):
            r = R(); r.close, r.ma20, r.ma60, r.ma200 = close, ma20, ma60, ma200
            r.ma20_slope5, r.adx, r.ret20, r.dd250 = slope, adx, ret20, dd
            r.limit_down, r.breadth = ld, br
            cases.append(_classify_trend(r))
        print("✅ synthetic:", cases)
        assert cases == ["UP_STRONG", "DOWN", "RANGE", "PANIC"], cases
        print("✅ SELFTEST OK")
        return 0
    if args.history:
        df = build_history(*args.history)
        print(f"{len(df)} 日 · {df.trade_date.min()}~{df.trade_date.max()}")
        print(df.tail(5)[["trade_date", "trend_state", "flow_confirmation",
                          "distribution_risk", "recovery_state"]].to_string(index=False))
        if args.check_no_lookahead:
            # 截断到 10 个随机日期，状态必须与全量同日期一致
            import random
            for d in random.sample(df.trade_date.tolist(), min(5, len(df))):
                sub = build_history(args.history[0], d)
                a = sub[sub.trade_date == d][["trend_state", "flow_confirmation"]].iloc[-1]
                b = df[df.trade_date == d][["trend_state", "flow_confirmation"]].iloc[-1]
                assert a.equals(b), (d, a.to_dict(), b.to_dict())
            print("✅ no-lookahead OK")
        return 0
    r = current(args.asof)
    print(json.dumps({k: (None if pd.isna(v) else v) for k, v in r.items()
                      if k in ("trade_date", "trend_state", "flow_confirmation",
                               "distribution_risk", "recovery_state", "flow_votes",
                               "flow_usable", "close", "breadth", "dd250")},
                     ensure_ascii=False, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
