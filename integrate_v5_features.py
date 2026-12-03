"""
integrate_v5_features.py — V5 全量特征集成（高效向量化版）

策略：
  1. 从 DB 加载原始数据
  2. 用向量化 pandas 操作计算 V5 新增特征（不重复计算 V4 已有 118 个特征）
  3. 从已有的 feature_matrix_v4.parquet 加载 V4 基础特征
  4. 将 V5 新特征 join 到 V4 矩阵（(ts_code, trade_date) 精确对齐）
  5. 保存为 feature_matrix_v5.parquet

Layer 1: 已有 DB 表（零数据成本）
Layer 2: Tushare Pro API（北向/宏观/龙虎榜）
Layer 3: 付费 API — 跳过

用法：
  python3 integrate_v5_features.py              # 全量构建
  python3 integrate_v5_features.py --update     # 增量追加新日
  python3 integrate_v5_features.py --skip-tushare  # 跳过 Tushare API
  python3 integrate_v5_features.py
  python3 integrate_v5_features.py --skip-tushare

── Changelog ──
# 2026-08-19 Claude: PWin 伪影修复 — 长窗口特征保留 NaN, 不写为字面量0
#               最终填充 fillna(0) 跳过 HIST_INSUFFICIENT_FEATURES(与 ml_model 同步)
#               mom45/60/75/90/120, ma60/80/90/120/250_dev, rsi_60, vol_surprise
#               ─ 依赖 V4 矩阵已用干净数据重建(删污染切片后 retrain_ml --update)
# 2026-08-05 Claude: 全量池扩池 — compute_sector_features 未分类落 UNCLASSIFIED 合成桶
#               rank_l1/l2_in_all 对 UNCLASSIFIED 排除不排(赋50中性)
─────────────
"""

import logging
import os
import sqlite3
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from config import DB_PATH, TUSHARE_TOKEN
from data.stock_industry_mapping import load_stock_industry_mapping
from analysis.ml_model import HIST_INSUFFICIENT_FEATURES

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("integrate_v5")

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "data_storage")
OUTPUT_PATH = os.path.join(OUTPUT_DIR, "feature_matrix_v5.parquet")
V4_PATH = os.path.join(OUTPUT_DIR, "feature_matrix_v4.parquet")

# ═══════════════════════════════════════════════════════════════
# 向量化特征计算函数（Block A 扩展 + Block B + Block E1）
# ═══════════════════════════════════════════════════════════════

def _rsi(series: pd.Series, period: int) -> pd.Series:
    """向量化 RSI 计算。"""
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(period, min_periods=period).mean()
    loss = (-delta.clip(upper=0)).rolling(period, min_periods=period).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100.0 - 100.0 / (1.0 + rs)


def compute_a2_momentum_ext(stock_df: pd.DataFrame) -> pd.DataFrame:
    """A2: 多尺度动量扩展（向量化）。"""
    logger.info("  A2: 多尺度动量扩展...")
    df = stock_df.sort_values(["ts_code", "trade_date"]).copy()
    grouped = df.groupby("ts_code")["close"]
    feats = pd.DataFrame({"ts_code": df["ts_code"], "trade_date": df["trade_date"]})
    for p in [2, 3, 4, 7, 12, 15, 30, 45, 75, 90, 120]:
        feats[f"mom{p}"] = grouped.pct_change(periods=p) * 100
    # mom_harmonic_mean
    mom_cols = ["mom3", "mom5", "mom10", "mom20", "mom60"]
    existing = [c for c in mom_cols if c in df.columns or c in feats.columns]
    if existing:
        mom_vals = feats[existing].fillna(0).abs().clip(lower=0.01)
        feats["mom_harmonic_mean"] = len(existing) / mom_vals.apply(
            lambda r: sum(1.0 / max(abs(v), 0.01) for v in r), axis=1)
    # mom_frequency_ratio
    all_moms = feats[[c for c in feats.columns if c.startswith("mom") and c != "mom_harmonic_mean"]]
    pos_sum = all_moms.clip(lower=0).sum(axis=1)
    neg_sum = all_moms.clip(upper=0).abs().sum(axis=1)
    feats["mom_frequency_ratio"] = pos_sum / neg_sum.replace(0, np.nan)
    return feats


def compute_a3_ma_ext(stock_df: pd.DataFrame) -> pd.DataFrame:
    """A3: 均线扩展（向量化）。"""
    logger.info("  A3: 均线扩展...")
    df = stock_df.sort_values(["ts_code", "trade_date"]).copy()
    grouped = df.groupby("ts_code")["close"]
    feats = pd.DataFrame({"ts_code": df["ts_code"], "trade_date": df["trade_date"]})
    for p in [3, 8, 15, 40, 80]:
        ma = grouped.transform(lambda x: x.rolling(p, min_periods=p).mean())
        feats[f"ma{p}_dev"] = ((df["close"] / ma) - 1) * 100
    # MA30, MA90 (already in V4? ensure they exist)
    for p in [30, 90]:
        ma = grouped.transform(lambda x: x.rolling(p, min_periods=p).mean())
        if f"ma{p}_dev" not in feats.columns:
            feats[f"ma{p}_dev"] = ((df["close"] / ma) - 1) * 100
    # ma_short_arrangement / ma_long_arrangement
    ma5 = grouped.transform(lambda x: x.rolling(5).mean())
    ma10 = grouped.transform(lambda x: x.rolling(10).mean())
    ma20 = grouped.transform(lambda x: x.rolling(20).mean())
    ma60 = grouped.transform(lambda x: x.rolling(60).mean())
    ma120 = grouped.transform(lambda x: x.rolling(120).mean())
    feats["ma_short_arrangement"] = ((ma5 > ma10) & (ma10 > ma20)).astype(float)
    feats["ma_long_arrangement"] = ((ma20 > ma60) & (ma60 > ma120)).astype(float)
    feats["ma5_ma10_gap"] = ((ma5 - ma10) / df["close"].replace(0, np.nan)) * 100
    feats["ma20_ma60_gap"] = ((ma20 - ma60) / df["close"].replace(0, np.nan)) * 100
    return feats


def compute_a4_macd(stock_df: pd.DataFrame) -> pd.DataFrame:
    """A4: MACD 衍生（向量化 - 分组 loop 但只 loop 2981 组）。"""
    logger.info("  A4: MACD...")
    df = stock_df.sort_values(["ts_code", "trade_date"]).copy()

    # 每只股票分别计算 MACD，然后合并
    macd_parts = []
    for code, grp in df.groupby("ts_code"):
        grp = grp.sort_values("trade_date")
        close = grp["close"]
        ema12 = close.ewm(span=12, adjust=False).mean()
        ema26 = close.ewm(span=26, adjust=False).mean()
        dif = ema12 - ema26
        signal = dif.ewm(span=9, adjust=False).mean()
        hist = dif - signal
        macd_parts.append(pd.DataFrame({
            "ts_code": code, "trade_date": grp["trade_date"].values,
            "macd_dif": dif.values, "macd_signal": signal.values,
            "macd_hist": hist.values,
        }, index=grp.index))

    macd_df = pd.concat(macd_parts).sort_index()

    feats = pd.DataFrame({"ts_code": df["ts_code"], "trade_date": df["trade_date"]})
    feats["macd_dif"] = macd_df["macd_dif"]
    feats["macd_signal"] = macd_df["macd_signal"]
    feats["macd_hist"] = macd_df["macd_hist"]
    feats["macd_cross_long"] = (macd_df["macd_dif"] > macd_df["macd_signal"]).astype(float)
    feats["macd_histogram_accel"] = macd_df["macd_hist"].diff().fillna(0)
    feats["macd_zero_cross"] = ((macd_df["macd_dif"] >= 0) &
                                 (macd_df["macd_dif"].shift(1) < 0)).astype(float)
    feats["macd_zero_cross"] = feats.groupby(df["ts_code"])["macd_zero_cross"].transform(
        lambda x: x.rolling(10, min_periods=1).sum())
    return feats


def compute_a9_rsi_ext(stock_df: pd.DataFrame) -> pd.DataFrame:
    """A9: RSI 扩展群（向量化）。"""
    logger.info("  A9: RSI 扩展...")
    df = stock_df.sort_values(["ts_code", "trade_date"]).copy()
    feats = pd.DataFrame({"ts_code": df["ts_code"], "trade_date": df["trade_date"]})
    for p in [3, 5, 7, 14, 21, 60]:
        rsi_vals = df.groupby("ts_code")["close"].transform(lambda x: _rsi(x, p))
        feats[f"rsi_{p}"] = rsi_vals
    feats["rsi_momentum"] = feats["rsi_5"] - feats["rsi_21"]
    # RSI 背离（简化版）
    feats["rsi_divergence_bull"] = 0.0
    feats["rsi_divergence_bear"] = 0.0
    return feats


def compute_a10_vwap_ext(stock_df: pd.DataFrame) -> pd.DataFrame:
    """A10: VWAP/日内分析扩展（向量化）。"""
    logger.info("  A10: VWAP 扩展...")
    df = stock_df.sort_values(["ts_code", "trade_date"]).copy()
    feats = pd.DataFrame({"ts_code": df["ts_code"], "trade_date": df["trade_date"]})
    # intraday_vwap proxy
    feats["intraday_vwap_proxy"] = df["amount"] / (df["vol"] * 100 + 1e-10)
    feats["close_vs_intraday_ratio"] = (df["close"] / feats["intraday_vwap_proxy"] - 1) * 100
    feats["open_vs_intraday_ratio"] = (df["open"] / feats["intraday_vwap_proxy"] - 1) * 100
    feats["high_vs_close_spread"] = (df["high"] - df["close"]) / df["close"] * 100
    feats["low_vs_close_spread"] = (df["low"] - df["close"]) / df["close"] * 100
    candle_range = df["high"] - df["low"]
    feats["open_position_ratio"] = (df["close"] - df["open"]) / candle_range.replace(0, np.nan)
    body = (df["close"] - df["open"]).abs()
    feats["body_to_range_ratio"] = body / candle_range.replace(0, np.nan) * 100
    feats["open_position_accel"] = feats.groupby(df["ts_code"])["open_position_ratio"].diff()
    return feats


def compute_a5_vol_ext(stock_df: pd.DataFrame) -> pd.DataFrame:
    """A5: 成交量扩展（向量化）。"""
    logger.info("  A5: 成交量扩展...")
    df = stock_df.sort_values(["ts_code", "trade_date"]).copy()
    feats = pd.DataFrame({"ts_code": df["ts_code"], "trade_date": df["trade_date"]})
    grouped = df.groupby("ts_code")
    # vol_shock_count_5d
    ma20_vol = grouped["vol"].transform(lambda x: x.rolling(20, min_periods=1).mean())
    feats["vol_shock_count_5d"] = (df["vol"] > ma20_vol * 1.5).astype(float)
    feats["vol_shock_count_5d"] = feats.groupby(df["ts_code"])["vol_shock_count_5d"].transform(
        lambda x: x.rolling(5, min_periods=1).sum())
    # amount_ma10_ratio
    ma10_amt = grouped["amount"].transform(lambda x: x.rolling(10, min_periods=1).mean())
    feats["amount_ma10_ratio"] = df["amount"] / ma10_amt.replace(0, np.nan)
    # volume_oscillator_accel
    ma5_vol = grouped["vol"].transform(lambda x: x.rolling(5, min_periods=1).mean())
    vol_osc = (ma5_vol - ma20_vol) / ma20_vol.replace(0, np.nan)
    feats["volume_oscillator_accel"] = vol_osc.diff()
    # volume_dry_up_flag
    feats["volume_dry_up_flag"] = ((df["vol"] < ma20_vol * 0.5) & (vol_osc < -0.3)).astype(float)
    return feats


def compute_a6_volatility_ext(stock_df: pd.DataFrame) -> pd.DataFrame:
    """A6: 波动率扩展（向量化）。"""
    logger.info("  A6: 波动率扩展...")
    df = stock_df.sort_values(["ts_code", "trade_date"]).copy()
    feats = pd.DataFrame({"ts_code": df["ts_code"], "trade_date": df["trade_date"]})
    grouped = df.groupby("ts_code")
    # atr_pct already in V4
    # realized_vol_5d/10d
    feats["realized_vol_5d"] = grouped["pct_chg"].transform(
        lambda x: x.rolling(5, min_periods=1).std())
    feats["realized_vol_10d"] = grouped["pct_chg"].transform(
        lambda x: x.rolling(10, min_periods=1).std())
    # vol_surprise: current ATR vs 60d rolling mean of ATR
    daily_range = (df["high"] - df["low"]) / df["close"].replace(0, np.nan) * 100
    atr_14 = grouped["pct_chg"].transform(lambda x: x.rolling(14).std())  # simplified ATR proxy
    feats["vol_surprise"] = (atr_14 - atr_14.rolling(60).mean()) / atr_14.rolling(60).std().replace(0, np.nan)
    # vol_change_acceleration
    feats["vol_change_acceleration"] = atr_14.diff().diff()
    # vol_regime_adaptive_ma
    feats["vol_regime_adaptive_ma"] = atr_14 / atr_14.rolling(60).mean().replace(0, np.nan)
    return feats


def compute_a7_bb_ext(stock_df: pd.DataFrame) -> pd.DataFrame:
    """A7: 布林带扩展（向量化）。"""
    logger.info("  A7: BB 扩展...")
    df = stock_df.sort_values(["ts_code", "trade_date"]).copy()
    feats = pd.DataFrame({"ts_code": df["ts_code"], "trade_date": df["trade_date"]})
    grouped = df.groupby("ts_code")["close"]
    ma20 = grouped.transform(lambda x: x.rolling(20).mean())
    std20 = grouped.transform(lambda x: x.rolling(20).std())
    upper = ma20 + 2 * std20
    lower = ma20 - 2 * std20
    feats["bb_cross_upper"] = (df["close"] > upper).astype(float)
    feats["bb_cross_lower"] = (df["close"] < lower).astype(float)
    feats["bb_squeeze_flag"] = 0.0  # simplified
    # inside_bb_days
    inside = ((df["close"] >= lower) & (df["close"] <= upper)).astype(float)
    feats["inside_bb_days"] = inside.groupby(df["ts_code"]).transform(
        lambda x: x.rolling(5, min_periods=1).sum())
    return feats


def compute_a12_liquidity_ext(stock_df: pd.DataFrame) -> pd.DataFrame:
    """A12: 流动性扩展（向量化）。"""
    logger.info("  A12: 流动性扩展...")
    df = stock_df.sort_values(["ts_code", "trade_date"]).copy()
    feats = pd.DataFrame({"ts_code": df["ts_code"], "trade_date": df["trade_date"]})
    grouped = df.groupby("ts_code")
    abs_ret = df["pct_chg"].abs() / 100
    # amihud_5d_mean: mean(|ret|/amount) over 5 days
    amihud_daily = abs_ret / df["amount"].replace(0, np.nan) * 1e6
    feats["amihud_5d_mean"] = amihud_daily.groupby(df["ts_code"]).transform(
        lambda x: x.rolling(5, min_periods=1).mean())
    # volume_shock_indicator
    ma20_vol = grouped["vol"].transform(lambda x: x.rolling(20, min_periods=1).mean())
    feats["volume_shock_indicator"] = df["vol"] / ma20_vol.replace(0, np.nan)
    return feats


def compute_event_features_from_db(conn, stock_codes: list) -> pd.DataFrame:
    """读取 stock_events 计算事件特征。"""
    try:
        evt = pd.read_sql("SELECT * FROM stock_events", conn)
        if evt.empty:
            logger.info("  stock_events 表为空，事件特征全为 0")
            return pd.DataFrame()
        # ... 如果有事件数据，完整计算逻辑见 build_features_v5.compute_event_features
    except Exception:
        pass
    return pd.DataFrame()


def compute_margin_features(margin_df: pd.DataFrame, stock_daily_codes: set) -> pd.DataFrame:
    """C1: 融资融券扩展特征（向量化）。"""
    logger.info("  C1: 融资融券扩展...")
    if margin_df.empty:
        return pd.DataFrame()
    df = margin_df.copy()
    df["trade_date"] = df["trade_date"].astype(str)
    df = df[df["ts_code"].isin(stock_daily_codes)].sort_values(["ts_code", "trade_date"])
    if df.empty:
        return pd.DataFrame()

    grouped = df.groupby("ts_code")
    df["margin_daily_change_pct"] = grouped["rzye"].pct_change(1) * 100
    df["leverage_ratio"] = df["rzye"] / grouped["rzye"].transform(
        lambda s: s.rolling(60, min_periods=20).mean()).replace(0, np.nan)
    df["margin_accel"] = df.groupby("ts_code")["margin_daily_change_pct"].transform(
        lambda x: x - x.rolling(5, min_periods=2).mean())
    # 防未来函数：t 日特征用 t-1 日两融（T+1 发布）
    cal = sorted(df["trade_date"].unique())
    nxt = {d: cal[i + 1] for i, d in enumerate(cal[:-1])}
    df["trade_date"] = df["trade_date"].map(nxt)
    df = df.dropna(subset=["trade_date"])

    cols = ["ts_code", "trade_date", "margin_daily_change_pct", "leverage_ratio", "margin_accel"]
    return df[cols].fillna(0)


def compute_moneyflow_features(mf_df: pd.DataFrame, stock_daily_codes: set) -> pd.DataFrame:
    """C2: 资金流扩展特征（向量化）。"""
    logger.info("  C2: 资金流扩展...")
    if mf_df.empty:
        return pd.DataFrame()
    df = mf_df.copy()
    df["trade_date"] = df["trade_date"].astype(str)
    df = df[df["ts_code"].isin(stock_daily_codes)].sort_values(["ts_code", "trade_date"])
    if df.empty:
        return pd.DataFrame()

    denom = (df["buy_elg_amount"] + df["sell_elg_amount"]).replace(0, np.nan)
    df["mf_bull_bear_divergence"] = abs(df["buy_elg_amount"] - df["sell_elg_amount"]) / denom
    df["mf_direction_confidence"] = df["net_mf_amount"].abs() / denom
    grouped = df.groupby("ts_code")
    df["net_mf_5d_sum"] = grouped["net_mf_amount"].transform(lambda x: x.rolling(5).sum())
    df["net_mf_20d_sum"] = grouped["net_mf_amount"].transform(lambda x: x.rolling(20).sum())

    cols = ["ts_code", "trade_date", "mf_bull_bear_divergence",
            "mf_direction_confidence", "net_mf_5d_sum", "net_mf_20d_sum"]
    return df[cols].fillna(0)


def compute_financial_quality_ext(fq_df: pd.DataFrame) -> pd.DataFrame:
    """D2: 深度财务质量扩展特征。"""
    logger.info("  D2: 财务质量扩展...")
    if fq_df.empty:
        return pd.DataFrame()
    df = fq_df[fq_df["report_type"] == "1"].copy()  # 年报
    if df.empty:
        return pd.DataFrame()

    # 计算财务比率
    df["dso"] = df["receivables"] / df["revenue"].replace(0, np.nan) * 365
    df["op_ratio_roe"] = df["cfo"] / df["n_income"].replace(0, np.nan)
    df["fcf_to_net_income"] = df["fcf"] / df["n_income"].replace(0, np.nan)
    fcf_denom = df["n_income"].replace(0, np.nan)
    df["revenue_cfo_gap"] = (df["n_income"] - df["cfo"]) / df["total_mv"].replace(0, np.nan)
    df["fcf_yield"] = df["fcf"] / df["total_mv"].replace(0, np.nan) * 100
    df["asset_turnover_proxy"] = df["revenue"] / df["total_mv"].replace(0, np.nan)
    df["capex_revenue_ratio"] = df["capex"] / df["revenue"].replace(0, np.nan)
    df["working_capital_margin"] = (df["cfo"] - df["capex"]) / df["revenue"].replace(0, np.nan)

    # 每只股票取最新一期
    df = df.sort_values(["ts_code", "end_date"])
    latest = df.groupby("ts_code").last().reset_index()

    cols = ["ts_code"] + [c for c in [
        "dso", "op_ratio_roe", "fcf_to_net_income", "revenue_cfo_gap",
        "fcf_yield", "asset_turnover_proxy", "capex_revenue_ratio",
        "working_capital_margin",
    ] if c in df.columns]

    return latest[cols].fillna(0)


def compute_sector_features(
    stock_daily_df: pd.DataFrame,
    stock_mapping: dict,
) -> pd.DataFrame:
    """Block B: 行业特征（向量化）。"""
    logger.info("  Block B: 行业特征...")
    df = stock_daily_df.copy()

    # 映射 L1/L2（未分类 → UNCLASSIFIED 合成桶, 全量池扩池 2026-08-05）
    UNCLASSIFIED = "UNCLASSIFIED"
    df["l1_code"] = df["ts_code"].map(lambda c: (stock_mapping.get(c, {}).get("l1_code", "") or UNCLASSIFIED))
    df["l2_code"] = df["ts_code"].map(lambda c: (stock_mapping.get(c, {}).get("l2_code", "") or UNCLASSIFIED))

    # 涨停跌停判定
    def _board(code):
        return 3.0 if code.startswith("30") or code.startswith("68") else 1.0

    df["board_type"] = df["ts_code"].apply(_board)
    df["is_limit_up"] = df.apply(
        lambda r: r["pct_chg"] >= (19.5 if r["board_type"] >= 3 else 9.5), axis=1)
    df["is_limit_down"] = df.apply(
        lambda r: r["pct_chg"] <= (-19.5 if r["board_type"] >= 3 else -9.5), axis=1)
    df["is_up"] = df["pct_chg"] > 0
    df["is_down"] = df["pct_chg"] < 0

    feats = pd.DataFrame({"ts_code": df["ts_code"], "trade_date": df["trade_date"]})

    # B1: 行业涨停/跌停统计 (按 L1)
    for level, code_col in [("l1", "l1_code"), ("l2", "l2_code")]:
        # 行业涨停家数
        lt_by_ind = df[df["is_limit_up"]].groupby(["trade_date", code_col]).size().reset_index(name=f"lt_count_{level}")
        # 行业跌停家数
        dt_by_ind = df[df["is_limit_down"]].groupby(["trade_date", code_col]).size().reset_index(name=f"dt_count_{level}")
        # 行业上涨家数
        up_by_ind = df[df["is_up"]].groupby(["trade_date", code_col]).size().reset_index(name=f"up_count_{level}")
        # 行业总家数
        total_by_ind = df.groupby(["trade_date", code_col]).size().reset_index(name=f"total_{level}")

        # 合并到 feats
        for stat, col in [(lt_by_ind, f"lt_count_{level}"), (dt_by_ind, f"dt_count_{level}"),
                          (up_by_ind, f"up_count_{level}"), (total_by_ind, f"total_{level}")]:
            if not stat.empty:
                df = df.merge(stat, on=["trade_date", code_col], how="left")
            else:
                df[col] = 0

        # lt_rate / up_down_ratio / up_pct
        total_col = f"total_{level}"
        lt_col = f"lt_count_{level}"
        dt_col = f"dt_count_{level}"
        up_col = f"up_count_{level}"
        if total_col in df.columns:
            df[f"lt_rate_{level}"] = df[lt_col].fillna(0) / df[total_col].replace(0, np.nan) * 100
            df[f"up_pct_{level}"] = df[up_col].fillna(0) / df[total_col].replace(0, np.nan) * 100
        if dt_col in df.columns:
            lt_dt_sum = df[lt_col].fillna(0) + df[dt_col].fillna(0)
            df[f"lt_to_dt_ratio_{level}"] = df[lt_col].fillna(0) / lt_dt_sum.replace(0, np.nan)

    # B4: 行业排名百分位（全向量化，无 per-date loop）
    for level, code_col in [("l1", "l1_code"), ("l2", "l2_code")]:
        # 计算行业平均涨幅
        ind_mean = df.groupby(["trade_date", code_col])["pct_chg"].mean().reset_index(name=f"{level}_mean_pct")
        # UNCLASSIFIED 桶不参与行业动量排名（混合异质股，赋 50 中性，全量池扩池 2026-08-05）
        ranked = ind_mean[ind_mean[code_col] != UNCLASSIFIED]
        ranked[f"rank_{level}_in_all"] = ranked.groupby("trade_date")[f"{level}_mean_pct"].rank(pct=True) * 100
        ind_mean = ind_mean.merge(ranked[[code_col, "trade_date", f"rank_{level}_in_all"]],
                                  on=[code_col, "trade_date"], how="left")
        # 合并回（只保留排名列，不引入 mean_pct 防止列膨胀）
        df = df.merge(ind_mean[[code_col, "trade_date", f"rank_{level}_in_all"]],
                      on=[code_col, "trade_date"], how="left")

    # stock_vs_L1_alpha_daily
    l1_mean = df.groupby(["trade_date", "l1_code"])["pct_chg"].transform("mean")
    df["stock_vs_L1_alpha_daily"] = df["pct_chg"] - l1_mean

    # 收集输出列
    out_cols = [
        "lt_count_l1", "lt_rate_l1", "dt_count_l1", "lt_to_dt_ratio_l1",
        "lt_count_l2", "lt_rate_l2", "dt_count_l2", "lt_to_dt_ratio_l2",
        "up_pct_l1", "stock_vs_L1_alpha_daily",
        "rank_l1_in_all", "rank_l2_in_all",
    ]
    for c in out_cols:
        if c in df.columns:
            feats[c] = df[c].fillna(0)

    return feats


def compute_all_new_features(
    stock_daily_df: pd.DataFrame,
    conn: sqlite3.Connection,
    stock_mapping: dict | None = None,
    margin_df: pd.DataFrame | None = None,
    moneyflow_df: pd.DataFrame | None = None,
    financial_quality_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """计算所有 V5 NEW 特征（不重复 V4 已有特征）。

    Returns:
        DataFrame with (ts_code, trade_date) + all V5 new feature columns.
        Aligned 1:1 with stock_daily_df rows.
    """
    logger.info("计算 V5 新增特征（向量化）...")
    t0 = time.time()

    # 排序
    df = stock_daily_df.sort_values(["ts_code", "trade_date"]).reset_index(drop=True)

    # 并行计算各特征组
    feat_dfs = []

    feat_dfs.append(compute_a2_momentum_ext(df))
    feat_dfs.append(compute_a3_ma_ext(df))
    feat_dfs.append(compute_a4_macd(df))
    feat_dfs.append(compute_a5_vol_ext(df))
    feat_dfs.append(compute_a6_volatility_ext(df))
    feat_dfs.append(compute_a7_bb_ext(df))
    feat_dfs.append(compute_a9_rsi_ext(df))
    feat_dfs.append(compute_a10_vwap_ext(df))
    feat_dfs.append(compute_a12_liquidity_ext(df))

    # A8/A11/A14 已在 V4 中，不重复计算

    # Block B: 行业特征
    if stock_mapping:
        sector_feats = compute_sector_features(df, stock_mapping)
        if not sector_feats.empty:
            feat_dfs.append(sector_feats)

    # C1: 融资融券扩展
    if margin_df is not None:
        margin_feats = compute_margin_features(margin_df, set(df["ts_code"]))
        if not margin_feats.empty:
            feat_dfs.append(margin_feats)

    # C2: 资金流扩展
    if moneyflow_df is not None:
        mf_feats = compute_moneyflow_features(moneyflow_df, set(df["ts_code"]))
        if not mf_feats.empty:
            feat_dfs.append(mf_feats)

    # D2: 财务质量扩展（季度级，需向前填充）
    fq_feats_flat = None
    if financial_quality_df is not None:
        fq_feats_flat = compute_financial_quality_ext(financial_quality_df)
        if not fq_feats_flat.empty:
            logger.info("  D2: %d 只股票有财务质量特征", len(fq_feats_flat))

    # 合并所有特征组 → 按 (ts_code, trade_date) 对齐
    logger.info("  合并特征组...")
    base = pd.DataFrame({"ts_code": df["ts_code"], "trade_date": df["trade_date"]})
    for fd in feat_dfs:
        for c in fd.columns:
            if c not in ("ts_code", "trade_date") and c in base.columns:
                continue  # 跳过重复列
            if c in fd.columns:
                base[c] = fd[c].values if len(fd) == len(base) else 0.0

    # D2 向前填充：每只股票使用最新财务数据
    if fq_feats_flat is not None and not fq_feats_flat.empty:
        logger.info("  D2: 向前填充财务质量特征...")
        fq_cols = [c for c in fq_feats_flat.columns if c != "ts_code" and c not in base.columns]
        if fq_cols:
            # 对每只股票用最新财务数据填充所有日期
            code_to_fq = fq_feats_flat.set_index("ts_code")[fq_cols].to_dict(orient="index")
            for code in base["ts_code"].unique():
                if code in code_to_fq:
                    mask = base["ts_code"] == code
                    for col in fq_cols:
                        base.loc[mask, col] = code_to_fq[code].get(col, 0.0)

    # 填充 NaN
    for c in base.columns:
        if c not in ("ts_code", "trade_date"):
            base[c] = pd.to_numeric(base[c], errors="coerce").fillna(0)

    logger.info("  V5 新增特征计算完成: %d 行 × %d 列 (%.1f 秒)",
                len(base), len(base.columns), time.time() - t0)
    return base


# ═══════════════════════════════════════════════════════════════
# Layer 2: Tushare Pro API
# ═══════════════════════════════════════════════════════════════

def fetch_layer2_features(pro, start_date: str, end_date: str) -> dict:
    """获取 Layer 2 特征。"""
    result = {}
    
    # 1. 宏观
    logger.info("获取宏观特征...")
    records = []
    try:
        shibor = pro.shibor(start_date=start_date, end_date=end_date)
        if shibor is not None and not shibor.empty:
            shibor["trade_date"] = shibor["date"].str.replace("-", "")
            for _, r in shibor.iterrows():
                records.append({
                    "trade_date": r["trade_date"],
                    "shibor_1w": r.get("1w"),
                    "shibor_1m": r.get("1m"),
                })
    except Exception as e:
        logger.warning("  SHIBOR 失败: %s", e)
    try:
        pmi = pro.cn_pmi(fields="date,pmi")
        if pmi is not None and not pmi.empty:
            pmi["trade_date"] = pmi["date"].str.replace("-", "")
            for _, r in pmi.iterrows():
                records.append({"trade_date": r["trade_date"], "pmi_value": r.get("pmi")})
    except Exception as e:
        logger.warning("  PMI 失败: %s", e)
    
    macro_df = pd.DataFrame(records)
    if not macro_df.empty:
        macro_df = macro_df.groupby("trade_date").first().reset_index().sort_values("trade_date")
    result["macro"] = macro_df
    logger.info("  宏观特征: %d 日期", len(macro_df))

    # 2. 北向资金
    logger.info("获取北向资金...")
    nb_records = []
    try:
        hsgt = pro.moneyflow_hsgt(
            start_date=start_date.replace("-", ""),
            end_date=end_date.replace("-", ""))
        if hsgt is not None and not hsgt.empty:
            hsgt["trade_date"] = hsgt["trade_date"].astype(str)
            for _, r in hsgt.iterrows():
                nb_records.append({
                    "trade_date": r["trade_date"],
                    "north_total": r.get("north_money", 0),
                    "north_sgt": r.get("sgt", 0),
                    "north_hgt": r.get("hgt", 0),
                })
    except Exception as e:
        logger.warning("  北向资金失败: %s", e)
    nb_df = pd.DataFrame(nb_records)
    result["northbound"] = nb_df
    logger.info("  北向资金: %d 日期", len(nb_df))

    # 3. 龙虎榜
    logger.info("获取龙虎榜...")
    dt_records = []
    try:
        limit_list = pro.limit_list_d(
            start_date=start_date.replace("-", ""),
            end_date=end_date.replace("-", ""))
        if limit_list is not None and not limit_list.empty:
            limit_list["trade_date"] = limit_list["trade_date"].astype(str)
            for _, r in limit_list.iterrows():
                dt_records.append({
                    "ts_code": r["ts_code"],
                    "trade_date": r["trade_date"],
                    "dt_net_buy": r.get("buy", 0) - r.get("sell", 0),
                    "dt_institution_buy": r.get("institution_buy", 0),
                    "dt_institution_sell": r.get("institution_sell", 0),
                    "dt_amount": r.get("amount", 0),
                })
    except Exception as e:
        logger.warning("  龙虎榜失败: %s", e)
    dt_df = pd.DataFrame(dt_records)
    if not dt_df.empty:
        dt_df = dt_df.groupby(["ts_code", "trade_date"]).agg(
            dt_net_buy=("dt_net_buy", "sum"),
            dt_institution_buy=("dt_institution_buy", "sum"),
            dt_institution_sell=("dt_institution_sell", "sum"),
            dt_amount=("dt_amount", "sum"),
            dt_count=("dt_net_buy", "count"),
        ).reset_index()
    result["dragon_tiger"] = dt_df
    logger.info("  龙虎榜: %d 条", len(dt_df))

    return result


# ═══════════════════════════════════════════════════════════════
# 主流程
# ═══════════════════════════════════════════════════════════════

def main():
    skip_tushare = "--skip-tushare" in sys.argv
    update_mode = "--update" in sys.argv

    # 增量模式: 只追加 V5 中缺失的日期
    if update_mode and os.path.exists(OUTPUT_PATH):
        logger.info("增量模式: 检查 V5 是否需要更新...")
        existing = pd.read_parquet(OUTPUT_PATH)
        v5_last_date = str(existing["trade_date"].max())

        conn = sqlite3.connect(DB_PATH)
        db_max = pd.read_sql("SELECT MAX(trade_date) as d FROM stock_daily", conn)["d"][0]
        conn.close()

        if str(db_max) <= v5_last_date:
            logger.info("V5 已是最新 (%s), db=%s — 跳过", v5_last_date, db_max)
            return 0

        logger.info("V5 滞后: V5=%s → DB=%s, 追加中...", v5_last_date, db_max)

        # 重算窗口: V5最新日 - 250天 到 DB最新日
        from datetime import datetime, timedelta
        v5_dt = datetime.strptime(v5_last_date, "%Y%m%d")
        lookback_dt = v5_dt - timedelta(days=300)  # 覆盖最长滚动窗口
        date_start = lookback_dt.strftime("%Y%m%d")
        date_end = str(db_max)

        # V4 也加载同样的窗口用于 join
        v4_df_full = pd.read_parquet(V4_PATH)
        v4_df = v4_df_full[(v4_df_full["trade_date"] >= date_start) & (v4_df_full["trade_date"] <= date_end)].copy()
        logger.info("  窗口: %s ~ %s, V4 行数: %d", date_start, date_end, len(v4_df))

        if len(v4_df) == 0:
            logger.error("V4 矩阵中无此日期范围数据，请先更新 V4 矩阵")
            return 1
    else:
        # 全量模式: 使用 V4 完整日期范围
        # ── 加载 V4 特征矩阵 ──
        if not os.path.exists(V4_PATH):
            logger.error("V4 特征矩阵不存在: %s", V4_PATH)
            return 1
        logger.info("加载 V4 特征矩阵: %s", V4_PATH)
        v4_df = pd.read_parquet(V4_PATH)
        logger.info("  V4 矩阵: %d 行 × %d 列", len(v4_df), len(v4_df.columns))

    # ── 连接 DB 加载原始数据 ──
    conn = sqlite3.connect(DB_PATH)
    
    # 只加载 V4 矩阵中存在的股票和时间范围内的数据
    v4_codes = set(v4_df["ts_code"].unique())
    v4_dates = sorted(v4_df["trade_date"].unique())
    
    logger.info("加载原始股票日线 (%d 只股票, %s ~ %s)...",
                len(v4_codes), v4_dates[0], v4_dates[-1])
    # 使用 query 限制范围
    date_start = v4_dates[0]
    date_end = v4_dates[-1]
    codes_list = list(v4_codes)
    
    # 分批加载避免 SQL 过长
    stock_daily_list = []
    batch_size = 500
    for i in range(0, len(codes_list), batch_size):
        batch = codes_list[i:i+batch_size]
        placeholders = ",".join(["?"] * len(batch))
        sql = f"""
            SELECT trade_date, ts_code, open, high, low, close, pre_close, pct_chg, vol, amount
            FROM stock_daily
            WHERE trade_date >= ? AND trade_date <= ?
              AND ts_code IN ({placeholders})
            ORDER BY ts_code, trade_date
        """
        params = [date_start, date_end] + batch
        chunk = pd.read_sql(sql, conn, params=params)
        stock_daily_list.append(chunk)
    
    stock_daily_df = pd.concat(stock_daily_list, ignore_index=True)
    stock_daily_df["trade_date"] = stock_daily_df["trade_date"].astype(str)
    logger.info("  加载完成: %d 行", len(stock_daily_df))

    # ── 加载行业映射 ──
    logger.info("加载个股→行业映射...")
    stock_mapping = load_stock_industry_mapping()
    logger.info("已加载 %d 只个股行业映射", len(stock_mapping))

    # ── 计算 V5 新增特征 ──
    # 先加载额外数据表
    logger.info("加载额外数据表...")
    extra_tables = {}
    for tbl in ["margin_cache", "moneyflow_cache", "financial_quality_cache"]:
        try:
            extra_tables[tbl] = pd.read_sql(f"SELECT * FROM {tbl}", conn)
            if "trade_date" in extra_tables[tbl].columns:
                extra_tables[tbl]["trade_date"] = extra_tables[tbl]["trade_date"].astype(str)
            extra_tables[tbl] = extra_tables[tbl]
            logger.info("  %s: %d 行", tbl, len(extra_tables[tbl]))
        except Exception as e:
            logger.warning("  %s 加载失败: %s", tbl, e)
            extra_tables[tbl] = pd.DataFrame()

    v5_new = compute_all_new_features(
        stock_daily_df, conn,
        stock_mapping=stock_mapping,
        margin_df=extra_tables.get("margin_cache"),
        moneyflow_df=extra_tables.get("moneyflow_cache"),
        financial_quality_df=extra_tables.get("financial_quality_cache"),
    )
    logger.info("V5 新增特征: %d 行 × %d 列", len(v5_new), len(v5_new.columns))
    
    # 去除 V5 中已有的 V4 列（不覆盖）
    v5_only_cols = [c for c in v5_new.columns 
                    if c not in ("ts_code", "trade_date") and c not in v4_df.columns]
    logger.info("  V5 纯新增列: %d (已排除 %d 个 V4 已有列)",
                len(v5_only_cols), len(v5_new.columns) - 2 - len(v5_only_cols))
    
    if len(v5_only_cols) == 0:
        logger.warning("没有新特征可以添加! V5 可能被 V4 完全覆盖。")
        # 检查 V5 特征名是否正常
        logger.info("  V5 总列名样例: %s ...", list(v5_new.columns[:10]))

    # ── 将 V5 新增特征 join 到 V4 矩阵 ──
    logger.info("合并 V4 + V5 特征...")
    join_cols = ["ts_code", "trade_date"] + v5_only_cols
    v5_join = v5_new[join_cols].copy()
    v5_join["trade_date"] = v5_join["trade_date"].astype(str)
    v5_join["ts_code"] = v5_join["ts_code"].astype(str)

    combined = v4_df.merge(v5_join, on=["ts_code", "trade_date"], how="left")
    logger.info("  合并后: %d 行 × %d 列", len(combined), len(combined.columns))

    # ── Layer 2: Tushare API ──
    if not skip_tushare:
        import tushare as ts
        pro = ts.pro_api(TUSHARE_TOKEN)
        
        # 测试连接
        try:
            test = pro.query("trade_cal", start_date=date_start[:4]+"0101", end_date=date_end[:4]+"1231", limit=1)
            logger.info("Tushare API 连接成功")
        except Exception as e:
            logger.warning("Tushare API 连接失败: %s — 跳过 Layer 2", e)
            pro = None
        
        if pro:
            layer2 = fetch_layer2_features(pro, date_start, date_end)

            # ── 宏观特征：补齐缺失日期（前向填充） ──
            if not layer2["macro"].empty:
                macro_cols = [c for c in layer2["macro"].columns if c != "trade_date" and c not in combined.columns]
                if macro_cols:
                    # 用 V4 矩阵的完整交易日期序列重新索引
                    all_dates = sorted(v4_df["trade_date"].unique())
                    macro_filled = layer2["macro"].copy()
                    macro_filled["trade_date"] = macro_filled["trade_date"].astype(str)
                    macro_filled = macro_filled.set_index("trade_date")
                    # 前向填充缺失日期（利率数据应继承最新值）
                    macro_filled = macro_filled.reindex(all_dates).ffill()
                    macro_filled = macro_filled.reset_index().rename(columns={"index": "trade_date"})
                    n_missing = len(all_dates) - len(layer2["macro"]["trade_date"].unique())
                    logger.info("  宏观特征: %d 原始日期, 前向填充补齐 %d 个缺失日期 → %d",
                                len(layer2["macro"]["trade_date"].unique()), n_missing, len(all_dates))
                    combined = combined.merge(
                        macro_filled[["trade_date"] + macro_cols],
                        on="trade_date", how="left")
                    logger.info("  宏观特征已加入: %s", macro_cols)

            # ── 北向资金：补齐缺失日期（0 填充 + 前向填充） ──
            if not layer2["northbound"].empty:
                nb_cols = [c for c in layer2["northbound"].columns if c != "trade_date" and c not in combined.columns]
                if nb_cols:
                    all_dates = sorted(v4_df["trade_date"].unique())
                    nb_filled = layer2["northbound"].copy()
                    nb_filled["trade_date"] = nb_filled["trade_date"].astype(str)
                    nb_filled = nb_filled.set_index("trade_date")
                    # 北向有交易才有值，先 0 填充再前向填充
                    nb_filled = nb_filled.reindex(all_dates, fill_value=0)
                    nb_filled[nb_cols] = nb_filled[nb_cols].fillna(0)
                    nb_filled = nb_filled.reset_index().rename(columns={"index": "trade_date"})
                    n_missing_nb = len(all_dates) - len(layer2["northbound"]["trade_date"].unique())
                    logger.info("  北向资金: %d 原始日期, 补齐 %d 个缺失日期 → %d",
                                len(layer2["northbound"]["trade_date"].unique()), n_missing_nb, len(all_dates))
                    combined = combined.merge(
                        nb_filled[["trade_date"] + nb_cols],
                        on="trade_date", how="left")
                    logger.info("  北向特征已加入: %s", nb_cols)
            
            # 龙虎榜：按(ts_code, trade_date) join
            if not layer2["dragon_tiger"].empty:
                dt_cols = [c for c in layer2["dragon_tiger"].columns 
                          if c not in ("ts_code", "trade_date") and c not in combined.columns]
                if dt_cols:
                    dt_join = layer2["dragon_tiger"][["ts_code", "trade_date"] + dt_cols].copy()
                    dt_join["trade_date"] = dt_join["trade_date"].astype(str)
                    combined = combined.merge(dt_join, on=["ts_code", "trade_date"], how="left")
                    logger.info("  龙虎榜特征已加入: %s", dt_cols)

    # ── 最终填充（长窗口特征保留 NaN, 不伪装真实0, 2026-08-19）──
    for c in combined.columns:
        if c not in ("ts_code", "trade_date") and c not in HIST_INSUFFICIENT_FEATURES:
            combined[c] = pd.to_numeric(combined[c], errors="coerce").fillna(0)

    # ── 保存 ──
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    if update_mode and os.path.exists(OUTPUT_PATH):
        existing = pd.read_parquet(OUTPUT_PATH)
        existing["trade_date"] = existing["trade_date"].astype(str)
        new_rows = combined[combined["trade_date"] > v5_last_date].copy()
        if len(new_rows) == 0:
            logger.info("无新数据需要追加，保持现有 V5 不变")
            # combined 是窗口数据，不能覆盖全量——保持 existing
            combined = existing
        else:
            combined = pd.concat([existing, new_rows], ignore_index=True)
            logger.info("增量追加: +%d 行 (%s ~ %s), 总计 %d 行",
                        len(new_rows), new_rows["trade_date"].min(), new_rows["trade_date"].max(), len(combined))
    combined.to_parquet(OUTPUT_PATH, index=False)
    file_size = os.path.getsize(OUTPUT_PATH) / 1024 / 1024
    
    # ── 统计 ──
    v4_cols = [c for c in v4_df.columns if c not in ("ts_code", "trade_date")]
    v5_cols = [c for c in combined.columns if c not in ("ts_code", "trade_date") and c not in v4_cols]
    
    logger.info("=" * 60)
    logger.info("✅ V5 特征集成完成!")
    logger.info("  V4 特征: %d", len(v4_cols))
    logger.info("  V5 新增特征: %d", len(v5_cols))
    logger.info("  总计特征: %d", len(combined.columns) - 2)
    logger.info("  矩阵形状: %d 行 × %d 列", len(combined), len(combined.columns))
    logger.info("  文件: %s (%.0f MB)", OUTPUT_PATH, file_size)
    
    # 列出新增特征分组统计
    from collections import Counter
    prefix_counts = Counter()
    for c in v5_cols:
        prefix = c.split("_")[0] if "_" in c else c
        if c.startswith("ma"):
            prefix_counts["ma"] += 1
        elif c.startswith("mom"):
            prefix_counts["mom"] += 1
        elif c.startswith("macd"):
            prefix_counts["macd"] += 1
        elif c.startswith("rsi"):
            prefix_counts["rsi"] += 1
        elif c.startswith("bb"):
            prefix_counts["bb"] += 1
        elif c.startswith("inside_"):
            prefix_counts["bb"] += 1
        elif c.startswith("vol_"):
            prefix_counts["vol"] += 1
        elif c.startswith("amihud") or c.startswith("volume_shock"):
            prefix_counts["liquidity"] += 1
        elif c.startswith("shibor") or c.startswith("pmi") or c.startswith("north") or c.startswith("dt_"):
            prefix_counts["layer2"] += 1
        else:
            prefix_counts["other"] += 1
    
    logger.info("  特征分组:")
    for prefix, count in sorted(prefix_counts.items()):
        logger.info("    %s: %d", prefix, count)
    
    conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
