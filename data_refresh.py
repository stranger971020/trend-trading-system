#!/usr/bin/env python3
"""
data_refresh.py — A股趋势交易系统 独立数据刷新脚本（数据层）

归档晨/晚报报告层（2026-08-03）后，由本脚本承担每晚数据刷新职责，
保证 V6 日报 (08:30) 读取的 DB 与特征矩阵保持最新。报告层与数据层彻底解耦。

刷新依赖链（顺序关键）:
  L1 行业指数 (sw_index_daily)  → L2 行业指数 (sw_l2_index_daily)
  → stock_daily → 融资 (margin_cache) → 资金流 (moneyflow_cache)
  → V4 特征 (retrain_ml --update) → V5 特征 (integrate_v5 --update)

用法:
  python3 data_refresh.py               # 常规刷新（约 30-50 分钟）
  python3 data_refresh.py --verify      # 仅检查各层新鲜度，不拉取
  python3 data_refresh.py --skip-moneyflow  # 跳过资金流（点额/限流紧张时）

── Changelog ──
# 2026-11-06 Hermes: P2接入国家队ETF数据层 — refresh_national_team() L6步骤(资金流后/V4前, ~15秒)
#   etf_share(fund_share快照型接口每日追加建历史) + etf_daily(fund_daily×核心池8只增量)
#   get_freshness 增列 etf_share; 一次性回填已完成(national_team_updater.py --backfill)
# 2026-08-19 Claude: Index Risk Gauge 数据层 — refresh_market_index 扩展为 4 指数
#               000001.SH上证 / 000300.SH沪深300 / 399001.SZ深成 / 399006.SZ创业板
#               → 写入 sw_index_daily(与现有 L1 行业共用表, 按 ts_code 去重插入)
#               供 backtest/v6_daily_report.compute_index_risk 多指数技术信号使用
# 2026-08-05 Claude: 全量池扩池 — 股票池扩到沪深全量(~4999)
#               refresh_stock_daily 传 list_dates(新股票按上市日回填)
#               新增 refresh_market_index(沪深300→sw_index_daily, 未分类行业代理+修复load_market_index回退bug)
#               告警: 个股刷新耗时从~25min增到~45min
─────────────
"""

import argparse
import logging
import os
import sqlite3
import subprocess
import sys
from datetime import datetime

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = SCRIPT_DIR
sys.path.insert(0, PROJECT_ROOT)

import config  # noqa: E402

DB_PATH = config.DB_PATH
DATA_DIR = config.DATA_DIR
TUSHARE_TOKEN = config.TUSHARE_TOKEN
V4_PATH = os.path.join(DATA_DIR, "feature_matrix_v4.parquet")
V5_PATH = os.path.join(DATA_DIR, "feature_matrix_v5.parquet")

LOG_PATH = os.path.join(PROJECT_ROOT, "logs", "data_refresh.log")
os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler(LOG_PATH), logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("data_refresh")


def refresh_l1_industry():
    """L1 行业指数 (sw_index_daily)"""
    from data.industry_mapping import load_industry_mapping
    from data.industry_daily_updater import init_db, fetch_and_store_incremental
    mapping = load_industry_mapping()
    conn = init_db()
    try:
        summary = fetch_and_store_incremental(conn, mapping)
        total = sum(summary.values())
        updated = sum(1 for v in summary.values() if v > 0)
        logger.info("L1 行业: %d/%d 更新, +%d 条", updated, len(mapping), total)
        return True
    finally:
        conn.close()


def refresh_l2_industry():
    """L2 行业指数 (sw_l2_index_daily)"""
    from data.l2_industry_updater import load_l2_mapping, fetch_and_store_l2
    l2_mapping = load_l2_mapping()
    summary = fetch_and_store_l2(DB_PATH, l2_mapping)
    logger.info("L2 行业: %d 活跃, +%d 条", summary.get("active", 0), summary.get("new_rows", 0))
    return True


def refresh_market_index():
    """市场指数 (4 指数 → sw_index_daily)。

    全量池扩池(2026-08-05): 未分类股票的行业相对特征用沪深300作市场指数代理。
    同时修复 load_market_index 因表内无 000300.SH 而回退到农林牧渔的潜在 bug。
    Index Risk Gauge(2026-08-19): 扩展到上证/沪深300/深成/创业板 4 指数,
    供大盘技术风险信号(均线破位/回撤/相对强弱)使用。
    """
    import config as _cfg
    import tushare as _ts
    from data.industry_daily_updater import init_db
    indices = [
        ("000001.SH", "上证指数"),
        ("000300.SH", "沪深300"),
        ("399001.SZ", "深证成指"),
        ("399006.SZ", "创业板指"),
    ]
    pro = _ts.pro_api(_cfg.TUSHARE_TOKEN)
    conn = init_db(DB_PATH)
    ok = True
    try:
        today = datetime.now().strftime("%Y%m%d")
        for ts_code, name in indices:
            try:
                df = pro.index_daily(ts_code=ts_code, start_date="20050101", end_date=today)
                if df is None or df.empty:
                    logger.warning("%s 拉取为空", name)
                    ok = False
                    continue
                rows = df[["trade_date", "open", "high", "low", "close", "vol", "amount"]].copy()
                rows["ts_code"] = ts_code
                rows["name"] = name
                # 只插不存在的 (trade_date, ts_code)
                existing = {r[0] for r in conn.execute(
                    "SELECT trade_date FROM sw_index_daily WHERE ts_code=?", (ts_code,)).fetchall()}
                new_rows = rows[~rows["trade_date"].astype(str).isin(existing)]
                if not new_rows.empty:
                    new_rows.to_sql("sw_index_daily", conn, if_exists="append", index=False)
                logger.info("%s: +%d 条 (总 %d)", name, len(new_rows), len(existing) + len(new_rows))
            except Exception as e:
                logger.error("%s 拉取失败: %s", name, e)
                ok = False
        return ok
    finally:
        conn.close()


def refresh_stock_daily():
    """个股日线 (stock_daily) — 全池增量。

    2026-12-05: 内部改为按交易日批量抓取（每交易日 1 次请求），常态约 1-2 分钟；
    仅对批量后仍落后的个股（停牌/复牌/长期缺口）逐股补。
    """
    from data.stock_industry_mapping import load_stock_industry_mapping, load_stock_universe
    from data.stock_daily_updater import fetch_all_stocks
    mapping = load_stock_industry_mapping()
    codes = sorted(mapping.keys())
    list_dates = {u["ts_code"]: u["list_date"] for u in load_stock_universe()}
    summary = fetch_all_stocks(DB_PATH, codes, list_dates=list_dates)
    logger.info("个股: %s", summary)
    return True


def refresh_margin():
    """融资余额 (margin_cache) — 单次全市场"""
    from analysis.margin_warning import fetch_today_margin
    fetch_today_margin()
    logger.info("融资: 完成")
    return True


def refresh_moneyflow(codes):
    """个股资金流 (moneyflow_cache) — 增量，仅拉已有覆盖股票(保持特征分布一致)"""
    from analysis.moneyflow_filter import fetch_and_cache_moneyflow
    result = fetch_and_cache_moneyflow(codes)
    logger.info("资金流: %d 只已缓存", len(result))
    return True


def refresh_national_team():
    """平准基金监测数据 (etf_share + etf_daily, ~15秒)。

    2026-11-06 Hermes: P2接入 — L6步骤。
      · ETF份额: tushare fund_share 快照型接口(仅最近1-2日) → 每日追加入库建历史
        (一次性回填已用交易所API完成, 见 data/national_team_updater.py --backfill)
      · ETF日线: tushare fund_daily × 核心池8只增量补拉
      · 指数点位/融资余额不在此取数 — 信号引擎直接读 sw_index_daily / margin_cache
    """
    from data.national_team_updater import _tushare_pro, refresh_etf_share, refresh_etf_daily
    import sqlite3 as _sqlite3
    conn = _sqlite3.connect(DB_PATH)
    try:
        pro = _tushare_pro()
        n1 = refresh_etf_share(pro, conn)
        n2 = refresh_etf_daily(pro, conn)
        logger.info("国家队ETF: etf_share +%d行, etf_daily +%d行", n1, n2)
    finally:
        conn.close()
    return True


def refresh_v4():
    """V4 特征矩阵 (retrain_ml --update)"""
    logger.info("刷新 V4 特征...")
    script = os.path.join(PROJECT_ROOT, "analysis", "retrain_ml.py")
    r = subprocess.run(
        [sys.executable, script, "--update"],
        cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=1800,
    )
    if r.returncode != 0:
        logger.error("V4 刷新失败: %s", (r.stderr or "")[-500:])
        return False
    for line in (r.stderr or "").split("\n"):
        if "新特征" in line or "数据集已保存" in line or "已是最新" in line:
            logger.info(line.strip())
    return True


def refresh_v5():
    """V5 特征矩阵 (integrate_v5 --update) — 依赖 V4 已刷新"""
    logger.info("刷新 V5 特征...")
    script = os.path.join(PROJECT_ROOT, "integrate_v5_features.py")
    r = subprocess.run(
        [sys.executable, script, "--update", "--skip-tushare"],
        cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=1800,
    )
    if r.returncode != 0:
        logger.error("V5 刷新失败: %s", (r.stderr or "")[-500:])
        return False
    for line in (r.stderr or "").split("\n"):
        if "增量追加" in line or "已是最新" in line or "矩阵形状" in line:
            logger.info(line.strip())
    return True


def get_freshness():
    """返回各层最新日期"""
    out = {}
    db = sqlite3.connect(DB_PATH)
    for table in ("stock_daily", "sw_index_daily", "sw_l2_index_daily", "margin_cache", "moneyflow_cache", "etf_share"):
        try:
            out[table] = db.execute(f"SELECT MAX(trade_date) FROM {table}").fetchone()[0]
        except Exception:
            out[table] = None
    db.close()
    import pandas as pd
    for name, path in (("V4", V4_PATH), ("V5", V5_PATH)):
        try:
            f = pd.read_parquet(path, columns=["trade_date"])
            out[name] = str(f["trade_date"].max())
        except Exception:
            out[name] = None
    return out


def verify_only():
    f = get_freshness()
    logger.info("─" * 40)
    logger.info("各层最新日期:")
    for k, v in f.items():
        logger.info("  %-18s %s", k, v)
    return 0


def main():
    parser = argparse.ArgumentParser(description="A股趋势交易系统 数据刷新")
    parser.add_argument("--verify", action="store_true", help="仅检查新鲜度")
    parser.add_argument("--skip-moneyflow", action="store_true", help="跳过资金流")
    args = parser.parse_args()

    t0 = datetime.now()
    logger.info("═" * 50)
    logger.info("data_refresh — %s", t0.strftime("%Y-%m-%d %H:%M"))
    logger.info("═" * 50)

    if args.verify:
        return verify_only()

    steps = [("L1 行业", refresh_l1_industry), ("L2 行业", refresh_l2_industry),
             ("沪深300", refresh_market_index)]
    # 个股(慢) 与 资金流 尽量延后，先行业
    failures = []

    for name, fn in steps:
        try:
            fn()
        except Exception as e:
            logger.error("%s 失败: %s", name, e)
            failures.append(name)

    # 个股日线（约 25 分钟）
    try:
        refresh_stock_daily()
    except Exception as e:
        logger.error("个股日线失败: %s", e)
        failures.append("stock_daily")

    # 融资
    try:
        refresh_margin()
    except Exception as e:
        logger.error("融资失败: %s", e)
        failures.append("margin")

    # 资金流（增量，仅已有覆盖股票）
    if not args.skip_moneyflow:
        try:
            conn = sqlite3.connect(DB_PATH)
            codes = [r[0] for r in conn.execute(
                "SELECT DISTINCT ts_code FROM moneyflow_cache").fetchall()]
            conn.close()
            if not codes:
                logger.warning("moneyflow_cache 无历史股票，跳过资金流")
            else:
                refresh_moneyflow(codes)
        except Exception as e:
            logger.error("资金流失败: %s", e)
            failures.append("moneyflow")

    # 国家队ETF份额/行情（~15秒，2026-11-06 P2接入）
    try:
        refresh_national_team()
    except Exception as e:
        logger.error("国家队ETF失败: %s", e)
        failures.append("national_team")

    # V4 → V5（顺序关键）
    if not refresh_v4():
        failures.append("V4")
    if not refresh_v5():
        failures.append("V5")

    # 最终新鲜度
    f = get_freshness()
    logger.info("─" * 40)
    logger.info("刷新后各层最新日期:")
    for k, v in f.items():
        logger.info("  %-18s %s", k, v)

    logger.info("═" * 50)
    logger.info("完成 — %s 秒 | 失败: %s", (datetime.now() - t0).total_seconds(), failures or "无")
    logger.info("═" * 50)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
