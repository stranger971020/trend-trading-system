from __future__ import annotations
"""
个股日线数据获取与存储
- 通过 Tushare pro.daily() 获取个股日线 OHLCV
- 增量更新：只拉取每个股票缺失的交易日
- 存储到 SQLite (sw_index_data.db → stock_daily)

── Changelog ──
# 2026-12-05 Claude: 抓取改为「按交易日批量」 — pro.daily(trade_date=D) 一次拿全市场
#   (~5578 行 / 1MB DataFrame / 0.3s)，替代逐股 4999 次 HTTP（25-45 分钟，代理一抖
#   就退化到数小时）。批量后仅对「仍落后」的个股逐股补（停牌/复牌/长期缺口）。
#   缺口 > BULK_MAX_MISSING_DAYS(30) 时仍走逐股，保留首次全量能力。
#   可用 STOCK_BULK_FETCH=0 关闭批量路径回退旧行为。
# 2026-08-05 Claude: 全量池扩池 — fetch_all_stocks 新增 list_dates 参数
#               新股票按上市日回填(点时间点), 避免拉上市前空数据
─────────────
"""


import logging
import os
import sqlite3
import time
from datetime import datetime, timedelta, timezone

import pandas as pd
import tushare as ts

from config import (
    TUSHARE_TOKEN,
    DB_PATH,
    STOCK_INITIAL_FETCH_DAYS,
    STOCK_API_RATE_LIMIT,
    API_RETRY_COUNT,
    API_RETRY_DELAY,
    MAX_STOCKS_PER_INDUSTRY,
    COL_TRADE_DATE,
    COL_TS_CODE,
    COL_OPEN,
    COL_HIGH,
    COL_LOW,
    COL_CLOSE,
    COL_VOL,
    COL_AMOUNT,
    COL_PCT_CHG,
    BEIJING_TZ_OFFSET,
)

logger = logging.getLogger(__name__)

_BEIJING_TZ = timezone(timedelta(hours=BEIJING_TZ_OFFSET))

# 建表 SQL
CREATE_STOCK_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS stock_daily (
    trade_date  TEXT    NOT NULL,
    ts_code     TEXT    NOT NULL,
    open        REAL,
    high        REAL,
    low         REAL,
    close       REAL,
    pre_close   REAL,
    pct_chg     REAL,
    vol         REAL,
    amount      REAL,
    PRIMARY KEY (trade_date, ts_code)
);
"""

CREATE_STOCK_INDEX_SQL = [
    "CREATE INDEX IF NOT EXISTS idx_sd_ts_code ON stock_daily(ts_code);",
    "CREATE INDEX IF NOT EXISTS idx_sd_trade_date ON stock_daily(trade_date);",
]


PROTECTION_FILE = os.path.join(os.path.dirname(DB_PATH), ".stock_daily_protected")


def _is_protected(db_path: str = DB_PATH) -> bool:
    """检查 stock_daily 是否受保护（禁止 DROP/TRUNCATE）。"""
    if not os.path.exists(PROTECTION_FILE):
        return False
    try:
        conn = sqlite3.connect(db_path)
        row = conn.execute("SELECT COUNT(*) FROM stock_daily").fetchone()
        conn.close()
        return row is not None and row[0] > 0
    except Exception:
        return False


def init_stock_table(db_path: str = DB_PATH) -> None:
    """确保 stock_daily 表存在。

    如果保护标记已存在且表非空，禁止 DROP/TRUNCATE 操作。
    """
    conn = sqlite3.connect(db_path)
    conn.execute(CREATE_STOCK_TABLE_SQL)
    for idx_sql in CREATE_STOCK_INDEX_SQL:
        conn.execute(idx_sql)
    conn.commit()
    conn.close()


def reprotect_stock_daily(db_path: str = DB_PATH) -> bool:
    """写入新数据后验证 stock_daily 完整性并确保保护标记存在。

    Returns:
        True 如果表中有数据且保护标记已存在或已创建
    """
    try:
        conn = sqlite3.connect(db_path)
        row = conn.execute("SELECT COUNT(*) FROM stock_daily").fetchone()
        conn.close()
        count = row[0] if row else 0
        if count > 0 and not os.path.exists(PROTECTION_FILE):
            with open(PROTECTION_FILE, "w") as f:
                f.write(
                    f"Protected: stock_daily contains historical data ({count} rows). "
                    f"Do NOT truncate or drop this table.\n"
                    f"Created: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
                )
            logger.info("数据保护标记已创建: %s (%d 行)", PROTECTION_FILE, count)
        return count > 0
    except Exception as e:
        logger.warning("数据保护检查失败: %s", e)
        return False


def _beijing_date_str() -> str:
    return datetime.now(_BEIJING_TZ).strftime("%Y%m%d")


def _get_existing_dates(conn: sqlite3.Connection, ts_code: str) -> set[str]:
    cur = conn.execute(
        "SELECT trade_date FROM stock_daily WHERE ts_code = ?", (ts_code,)
    )
    return {row[0] for row in cur.fetchall()}


def _count_stock_rows(conn: sqlite3.Connection, ts_code: str) -> int:
    cur = conn.execute(
        "SELECT COUNT(*) FROM stock_daily WHERE ts_code = ?", (ts_code,)
    )
    return cur.fetchone()[0]


def fetch_stock_daily(ts_code: str, start_date: str, end_date: str) -> pd.DataFrame | None:
    """通过 Tushare pro.daily() 获取单只个股日线数据。

    Args:
        ts_code: 股票代码，如 "000001.SZ"
        start_date: 起始日期 YYYYMMDD
        end_date: 截止日期 YYYYMMDD

    Returns:
        DataFrame with columns: ts_code, trade_date, open, high, low,
        close, pre_close, pct_chg, vol, amount
    """
    pro = ts.pro_api(TUSHARE_TOKEN)

    for attempt in range(1, API_RETRY_COUNT + 1):
        try:
            df = pro.daily(
                ts_code=ts_code,
                start_date=start_date,
                end_date=end_date,
            )
            if df is not None and not df.empty:
                return df
            else:
                logger.debug("%s: %s→%s 无数据", ts_code, start_date, end_date)
                return None
        except Exception as e:
            logger.warning(
                "%s 第 %d/%d 次获取失败: %s", ts_code, attempt, API_RETRY_COUNT, e
            )
            if attempt < API_RETRY_COUNT:
                time.sleep(API_RETRY_DELAY)

    logger.error("%s 获取彻底失败", ts_code)
    return None


def update_stocks_for_industries(
    db_path: str,
    industry_stocks: dict[str, list[str]],
    recent_only: bool = False,
) -> dict:
    """为指定行业的个股获取并存储日线数据。

    策略：
    - 首次运行：拉取 STOCK_INITIAL_FETCH_DAYS 个交易日（约1年）
    - 后续运行：只拉取数据库中不存在的日期
    - 每行业最多取 MAX_STOCKS_PER_INDUSTRY 只（按代码排序）

    Args:
        db_path: 数据库路径
        industry_stocks: {"801780.SI": ["000001.SZ", ...], ...}
        recent_only: True 则只拉最近 15 天缺失数据

    Returns:
        {"total_stocks": N, "updated": M, "new_rows": R}
    """
    init_stock_table(db_path)
    conn = sqlite3.connect(db_path)
    end_date = _beijing_date_str()

    total_stocks = 0
    updated_stocks = 0
    total_new_rows = 0

    for l1_code, stock_codes in industry_stocks.items():
        # 每行业限制数量
        selected = sorted(stock_codes)[:MAX_STOCKS_PER_INDUSTRY]
        logger.info(
            "行业 %s: %d 只成分股，选取 %d 只",
            l1_code, len(stock_codes), len(selected),
        )

        for idx, ts_code in enumerate(selected):
            total_stocks += 1
            existing = _get_existing_dates(conn, ts_code)

            if existing:
                latest = max(existing)
                start_dt = datetime.strptime(latest, "%Y%m%d") + timedelta(days=1)
                start_date = start_dt.strftime("%Y%m%d")
            else:
                # 首次获取，回溯交易日
                start_dt = datetime.strptime(end_date, "%Y%m%d") - timedelta(
                    days=int(STOCK_INITIAL_FETCH_DAYS * 1.6)
                )
                start_date = start_dt.strftime("%Y%m%d")

            if start_date > end_date:
                continue

            df = fetch_stock_daily(ts_code, start_date, end_date)

            if df is not None and not df.empty:
                # 过滤已存在日期
                df["trade_date"] = df["trade_date"].astype(str)
                df_new = df[~df["trade_date"].isin(existing)]

                if not df_new.empty:
                    # 标准化列
                    cols = ["ts_code", "trade_date", "open", "high", "low",
                            "close", "pre_close", "pct_chg", "vol", "amount"]
                    df_write = df_new[cols].copy()
                    try:
                        df_write.to_sql(
                            "stock_daily", conn, if_exists="append", index=False
                        )
                    except Exception:
                        # 逐行插入
                        placeholders = ", ".join(["?" for _ in cols])
                        sql = (
                            f"INSERT OR IGNORE INTO stock_daily "
                            f"({', '.join(cols)}) VALUES ({placeholders})"
                        )
                        for _, row in df_write.iterrows():
                            conn.execute(sql, [row[c] for c in cols])

                    conn.commit()
                    new_rows = len(df_new)
                    total_new_rows += new_rows
                    updated_stocks += 1

                    if idx == 0 or new_rows > 10:
                        logger.info(
                            "  %s: +%d 条 (%d 条历史)",
                            ts_code, new_rows, len(existing) + new_rows,
                        )

            # 限速
            time.sleep(STOCK_API_RATE_LIMIT)

    conn.close()
    reprotect_stock_daily(db_path)
    result = {
        "total_stocks": total_stocks,
        "updated": updated_stocks,
        "new_rows": total_new_rows,
    }
    logger.info(
        "个股数据: %d 只股票, %d 只有更新, +%d 条新记录",
        total_stocks, updated_stocks, total_new_rows,
    )
    return result


BULK_MAX_MISSING_DAYS = 30   # 缺口超过这个天数走逐股（首次全量/长期断档）
BULK_COLS = ["ts_code", "trade_date", "open", "high", "low",
             "close", "pre_close", "pct_chg", "vol", "amount"]


def _trading_days_between(start_date: str, end_date: str) -> list[str]:
    """交易日历（Tushare trade_cal, 1 次调用）。失败时退回工作日近似。"""
    if start_date > end_date:
        return []
    try:
        pro = ts.pro_api(TUSHARE_TOKEN)
        cal = pro.trade_cal(exchange="SSE", start_date=start_date,
                            end_date=end_date, is_open="1")
        if cal is not None and not cal.empty:
            return sorted(cal["cal_date"].astype(str).tolist())
    except Exception as e:  # noqa: BLE001
        logger.warning("trade_cal 获取失败，退回工作日近似: %s", e)
    out, d = [], datetime.strptime(start_date, "%Y%m%d")
    end = datetime.strptime(end_date, "%Y%m%d")
    while d <= end:
        if d.weekday() < 5:
            out.append(d.strftime("%Y%m%d"))
        d += timedelta(days=1)
    return out


def _bulk_fetch_by_date(conn: sqlite3.Connection, dates: list[str],
                        universe: set[str]) -> int:
    """按交易日批量抓全市场（每交易日 1 次请求，约 5578 行 / 数 MB）。

    2026-12-05: 替代原来的逐股循环。逐股需要 ~5000 次 HTTP（每笔还要 sleep +
    重试），代理一抖就退化成几小时；按 trade_date 一次拿全市场，时间从
    25-45 分钟降到数秒，内存只多一个 5MB 的 DataFrame。
    """
    if not dates:
        return 0
    pro = ts.pro_api(TUSHARE_TOKEN)
    total = 0
    for d in dates:
        df = None
        for attempt in range(1, API_RETRY_COUNT + 1):
            try:
                df = pro.daily(trade_date=d)
                break
            except Exception as e:  # noqa: BLE001
                logger.warning("批量 %s 第 %d/%d 次失败: %s", d, attempt, API_RETRY_COUNT, e)
                if attempt < API_RETRY_COUNT:
                    time.sleep(API_RETRY_DELAY)
        if df is None or df.empty:
            logger.warning("批量 %s 无数据（非交易日或源未发布）", d)
            continue
        df = df[df["ts_code"].isin(universe)]
        rows = [(str(r.trade_date), r.ts_code, r.open, r.high, r.low, r.close,
                 r.pre_close, r.pct_chg, r.vol, r.amount)
                for r in df.itertuples(index=False)]
        conn.executemany(
            "INSERT OR IGNORE INTO stock_daily "
            "(trade_date, ts_code, open, high, low, close, pre_close, pct_chg, vol, amount) "
            "VALUES (?,?,?,?,?,?,?,?,?,?)", rows)
        conn.commit()
        total += len(rows)
        logger.info("批量 %s: %d 行（全市场 %d，过滤前）", d, len(rows), len(df))
    return total


def fetch_all_stocks(
    db_path: str,
    stock_codes: list[str],
    list_dates: dict[str, str] | None = None,
) -> dict:
    """全量拉取所有个股日线数据（首次慢，后续增量快）。

    Args:
        db_path: 数据库路径
        stock_codes: 全部需要拉取的股票代码（如 4999 只）
        list_dates: 可选 {ts_code: 上市日期YYYYMMDD}，新股票按上市日作为起点
                    （点时间点宇宙，避免拉上市前空数据）
    """
    init_stock_table(db_path)
    conn = sqlite3.connect(db_path)
    end_date = _beijing_date_str()

    total_new_rows = 0
    updated_stocks = 0

    # ── 2026-12-05: 批量路径 ──────────────────────────────────────────
    # 全市场按交易日一次抓取；只有「批量后仍落后」的个股（停牌/新股）才逐股补。
    bulk_used = False
    _latest = conn.execute("SELECT MAX(trade_date) FROM stock_daily").fetchone()[0]
    if _latest and _latest < end_date and not os.environ.get("STOCK_BULK_FETCH") == "0":
        start_dt = datetime.strptime(_latest, "%Y%m%d") + timedelta(days=1)
        missing = _trading_days_between(start_dt.strftime("%Y%m%d"), end_date)
        if not missing:
            # 已是最新：直接复用批量路径的跳过逻辑，避免对 4999 只逐个发空请求
            bulk_used = True
            logger.info("无待补交易日（最新 %s）", _latest)
        elif len(missing) <= BULK_MAX_MISSING_DAYS:
            universe = set(stock_codes)
            total_new_rows += _bulk_fetch_by_date(conn, missing, universe)
            bulk_used = True
            logger.info("批量补齐 %d 个交易日，+%d 条", len(missing), total_new_rows)
        elif len(missing) > BULK_MAX_MISSING_DAYS:
            logger.warning("缺口 %d 个交易日 > %d，退回逐股全量",
                           len(missing), BULK_MAX_MISSING_DAYS)

    # 批量后仍落后的个股（停牌未补、新股无历史）
    _filled = conn.execute("SELECT MAX(trade_date) FROM stock_daily").fetchone()[0] or _latest

    for idx, ts_code in enumerate(stock_codes):
        existing = _get_existing_dates(conn, ts_code)
        if bulk_used and existing and max(existing) >= (_filled or ""):
            continue   # 批量路径已覆盖到最新交易日
        if existing:
            latest = max(existing)
            start_dt = datetime.strptime(latest, "%Y%m%d") + timedelta(days=1)
            start_date = start_dt.strftime("%Y%m%d")
        else:
            # 点时间点: 新股从上市日起, 上限 STOCK_INITIAL_FETCH_DAYS*1.6
            min_dt = datetime.strptime(end_date, "%Y%m%d") - timedelta(days=int(STOCK_INITIAL_FETCH_DAYS * 1.6))
            if list_dates:
                ld = list_dates.get(ts_code, "")
                if ld:
                    try:
                        ld_dt = datetime.strptime(ld, "%Y%m%d")
                        min_dt = max(min_dt, ld_dt)
                    except ValueError:
                        pass
            start_date = min_dt.strftime("%Y%m%d")

        if start_date > end_date:
            continue

        df = fetch_stock_daily(ts_code, start_date, end_date)
        if df is not None and not df.empty:
            df["trade_date"] = df["trade_date"].astype(str)
            df_new = df[~df["trade_date"].isin(existing)]
            if not df_new.empty:
                cols = ["ts_code", "trade_date", "open", "high", "low", "close", "pre_close", "pct_chg", "vol", "amount"]
                df_write = df_new[cols].copy()
                try:
                    df_write.to_sql("stock_daily", conn, if_exists="append", index=False)
                except Exception:
                    placeholders = ", ".join(["?" for _ in cols])
                    sql = f"INSERT OR IGNORE INTO stock_daily ({', '.join(cols)}) VALUES ({placeholders})"
                    for _, row in df_write.iterrows():
                        conn.execute(sql, [row[c] for c in cols])
                conn.commit()
                total_new_rows += len(df_new)
                updated_stocks += 1

        if (idx + 1) % 100 == 0:
            pct = (idx + 1) / len(stock_codes) * 100
            logger.info("  全量进度: %d/%d (%.0f%%), +%d 条", idx + 1, len(stock_codes), pct, total_new_rows)

        time.sleep(STOCK_API_RATE_LIMIT)

    conn.close()
    reprotect_stock_daily(db_path)
    result = {"total_stocks": len(stock_codes), "updated": updated_stocks, "new_rows": total_new_rows}
    logger.info("全量个股: %d 只, %d 更新, +%d 条", len(stock_codes), updated_stocks, total_new_rows)
    return result


def load_stock_daily(
    db_path: str,
    stock_codes: list[str],
    min_rows: int = 10,
) -> pd.DataFrame:
    """从数据库加载个股日线数据。

    Args:
        db_path: 数据库路径
        stock_codes: 需要加载的股票代码列表
        min_rows: 每只股票至少需要的数据行数

    Returns:
        DataFrame，按 ts_code, trade_date 排序
    """
    if not stock_codes:
        return pd.DataFrame()

    conn = sqlite3.connect(db_path)

    # 分批查询以避免 SQL 过长
    batch_size = 500
    frames = []
    for i in range(0, len(stock_codes), batch_size):
        batch = stock_codes[i:i + batch_size]
        placeholders = ", ".join(["?" for _ in batch])
        query = f"""
            SELECT trade_date, ts_code, open, high, low, close,
                   pre_close, pct_chg, vol, amount
            FROM stock_daily
            WHERE ts_code IN ({placeholders})
            ORDER BY ts_code, trade_date ASC
        """
        df = pd.read_sql_query(query, conn, params=batch)
        if not df.empty:
            frames.append(df)

    conn.close()

    if not frames:
        return pd.DataFrame()

    df_all = pd.concat(frames, ignore_index=True)

    # 过滤数据不足的股票
    counts = df_all.groupby(COL_TS_CODE).size()
    valid_codes = counts[counts >= min_rows].index.tolist()
    if len(valid_codes) < len(stock_codes):
        dropped = set(stock_codes) - set(valid_codes)
        logger.debug("以下个股数据不足 %d 条，已排除: %d 只", min_rows, len(dropped))

    return df_all[df_all[COL_TS_CODE].isin(valid_codes)].copy()
