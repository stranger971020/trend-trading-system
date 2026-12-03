from __future__ import annotations
"""
融资背离预警
- 用 Tushare margin_detail 获取融资余额
- 行业融资余额下降 + 价格仍涨 → 融资背离 = 见顶信号增强
"""

import logging
import sqlite3
import time
from datetime import datetime, timedelta, timezone

import pandas as pd
import tushare as ts

from config import (
    TUSHARE_TOKEN,
    DB_PATH,
    BEIJING_TZ_OFFSET,
    COL_TRADE_DATE,
    COL_TS_CODE,
    COL_CLOSE,
)

logger = logging.getLogger(__name__)

CREATE_MARGIN_TABLE = """
CREATE TABLE IF NOT EXISTS margin_cache (
    trade_date TEXT NOT NULL,
    ts_code    TEXT NOT NULL,
    rzye       REAL,
    rzmre      REAL,
    rqye       REAL,
    PRIMARY KEY (trade_date, ts_code)
);
"""

MIN_FULL_ROWS = 4000   # 全市场约 4490 只；低于此视为当日抓取不完整


def _init_table():
    conn = sqlite3.connect(DB_PATH)
    conn.execute(CREATE_MARGIN_TABLE)
    cols = {r[1] for r in conn.execute("PRAGMA table_info(margin_cache)")}
    if "rqye" not in cols:          # 2026-12-03: 补融券余额，支持两融合计
        conn.execute("ALTER TABLE margin_cache ADD COLUMN rqye REAL")
    conn.commit()
    conn.close()


def fetch_today_margin(days: int = 30) -> bool:
    """回补最近 N 天缺失/不完整的全市场两融数据（幂等）。

    2026-12-03 修复：原逻辑找到任意一天已有 >100 行就 return True，
    导致 12-02 等缺口永远不会补；11-20 只写入 2019/4491 行也未被识别，
    「5日变化」拿半覆盖日做分母，V6 里出现 +95.12% 的假趋势。
    现在逐日检查覆盖度，<4000 行就重抓并整日替换；顺带写入 rqye（融券余额）。
    """
    _init_table()
    conn = sqlite3.connect(DB_PATH)
    try:
        pro = ts.pro_api(TUSHARE_TOKEN)
        now = datetime.now(timezone(timedelta(hours=BEIJING_TZ_OFFSET)))
        start = now - timedelta(days=days)
        have = {d: (n, null_rq) for d, n, null_rq in conn.execute(
            "SELECT trade_date, COUNT(*), "
            "SUM(CASE WHEN rqye IS NULL THEN 1 ELSE 0 END) "
            "FROM margin_cache WHERE trade_date>=? GROUP BY trade_date",
            (start.strftime("%Y%m%d"),))}
        targets = []
        d = now.date()
        while d >= start.date():
            if d.weekday() < 5:
                ds = d.strftime("%Y%m%d")
                n, null_rq = have.get(ds, (0, 0))
                if n < MIN_FULL_ROWS or null_rq > 100:
                    targets.append(ds)
            d -= timedelta(days=1)

        filled = 0
        for trade_date in targets:
            try:
                df = pro.margin_detail(trade_date=trade_date)
            except Exception as e:  # noqa: BLE001
                logger.warning("margin_detail %s 失败: %s", trade_date, e)
                time.sleep(1)
                continue
            if df is None or df.empty:
                continue
            rows = [(str(r["trade_date"]), str(r["ts_code"]),
                     r.get("rzye"), r.get("rzmre"), r.get("rqye"))
                    for _, r in df.iterrows()]
            # 整日替换：既补缺口，也修复半截数据
            conn.execute("DELETE FROM margin_cache WHERE trade_date=?", (trade_date,))
            conn.executemany(
                "INSERT OR REPLACE INTO margin_cache "
                "(trade_date, ts_code, rzye, rzmre, rqye) VALUES (?,?,?,?,?)", rows)
            conn.commit()
            filled += 1
            logger.info("两融数据: %s → %d 条", trade_date, len(rows))
            time.sleep(0.2)

        total = conn.execute("SELECT COUNT(*) FROM margin_cache").fetchone()[0]
        if filled:
            logger.info("两融回补完成: %d 天（窗口 %d 天）", filled, days)
        return total > 0
    finally:
        conn.close()


def detect_margin_divergence(
    daily_df: pd.DataFrame,
    stock_mapping: dict[str, dict[str, str]] | None = None,
) -> list[dict]:
    """检测行业融资背离。

    Returns:
        [{"industry": "电子", "price_change": 3.2, "margin_change": -5.1}, ...]
    """
    conn = sqlite3.connect(DB_PATH)
    cur = conn.execute("SELECT DISTINCT trade_date FROM margin_cache ORDER BY trade_date DESC LIMIT 30")
    dates = [r[0] for r in cur.fetchall()]

    if len(dates) < 5:
        conn.close()
        return []

    recent_5 = dates[:5]
    prev_20 = dates[5:20] if len(dates) > 5 else dates[5:]

    # 构建 stock→industry 映射
    stock_to_l1 = {}
    if stock_mapping:
        for code, info in stock_mapping.items():
            stock_to_l1[code] = info.get("l1_code", "")

    # 按行业汇总融资余额
    cur2 = conn.execute(f"""
        SELECT mc.ts_code, mc.trade_date, mc.rzye
        FROM margin_cache mc
        WHERE mc.trade_date IN ({','.join(['?' for _ in dates])})
    """, dates)

    # 汇总
    industry_margin: dict[str, list[float]] = {}
    for ts_code, td, rzye in cur2.fetchall():
        l1 = stock_to_l1.get(ts_code, "")
        if not l1:
            continue
        if l1 not in industry_margin:
            industry_margin[l1] = {"recent": [], "prev": []}
        if td in recent_5:
            industry_margin[l1]["recent"].append(rzye or 0)
        elif td in prev_20:
            industry_margin[l1]["prev"].append(rzye or 0)

    conn.close()

    # 检测背离
    divergences = []
    for l1_code, data in industry_margin.items():
        if not data["recent"] or not data["prev"]:
            continue
        recent_avg = sum(data["recent"]) / len(data["recent"])
        prev_avg = sum(data["prev"]) / len(data["prev"])
        if prev_avg > 0:
            margin_change = (recent_avg / prev_avg - 1) * 100
        else:
            continue

        # 获取行业价格变化
        ind_df = daily_df[daily_df[COL_TS_CODE] == l1_code].sort_values(COL_TRADE_DATE)
        if len(ind_df) >= 6:
            price_change = (ind_df[COL_CLOSE].iloc[-1] / ind_df[COL_CLOSE].iloc[-6] - 1) * 100
        else:
            price_change = 0

        # 融资降 + 价格涨 = 背离
        if margin_change < -3 and price_change > 0:
            divergences.append({
                "industry_code": l1_code,
                "margin_change": round(margin_change, 1),
                "price_change": round(price_change, 1),
            })

    if divergences:
        logger.info("融资背离: %d 个行业", len(divergences))
    return divergences
