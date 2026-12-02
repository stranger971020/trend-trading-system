#!/usr/bin/env python3
"""
national_team_updater.py — 平准基金(国家队)监测模块 · 数据层

职责: 维护 etf_share (ETF份额日度) + etf_daily (ETF日线行情) 两张表,
写入 sw_index_data.db（与 v6 主库同库, 便于报告层单连接读取）。

设计原则（不重复取数）:
- ETF份额: tushare fund_share 是【快照型】接口(仅返回最近1-2日),
  → 每日一次批量调用覆盖全市场1200+只ETF(无逐只循环), 追加入库建历史。
- ETF行情: tushare fund_daily, 核心池8只 × 增量补拉。
- 指数点位/融资余额: 【不取数】, 报告层直接读已有 sw_index_daily / margin_cache。

用法:
  python3 data/national_team_updater.py              # 常规刷新(当日追加)
  python3 data/national_team_updater.py --backfill   # 一次性历史回填(~60交易日)
  python3 data/national_team_updater.py --verify     # 仅检查新鲜度

── Changelog ──
# 2026-11-06 Hermes: 审计修复 —
#   · 回填份额单位 份→万份(AKSHARE_SHARE_TO_WAN), 与tushare一致; 迁移脚本 data/migrate_etf_share_units.py
#   · refresh_etf_share 增加单位守护: 与库内最近一期量级差>10x → 拒绝写入并抛错(不静默)
#   · refresh_etf_daily 改真增量(从库内max(trade_date)+1), 原每晚重拉2024年以来全历史
#   · 行情池扩展为核心+行业11只(金额口径需要价格)
# 2026-12-02 Claude: 数据层日检落地 —
#   · --verify 增新鲜度判定: 以 sw_index_daily 为行情日历, 期望=倒数第2个交易日,
#     容纳「上交所份额 T+1 晚间发布」造成的 1 日结构性滞后; 另查最新期核心池 8/8 完整;
#   · 有滞后/缺口时退出码非零(原恒 0, cron 无从察觉); 工作日 08:35 cron 调用。
# 2026-11-06 Hermes: 初版。数据源验证记录见 raw/articles/平准基金追踪方案_20261106.md
─────────────
"""

import argparse
import logging
import os
import sqlite3
import sys
from datetime import datetime, timedelta

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, PROJECT_ROOT)

import config  # noqa: E402

DB_PATH = config.DB_PATH
CORE_POOL = [
    ("510300.SH", "华泰柏瑞沪深300ETF"),
    ("510310.SH", "易方达沪深300ETF"),
    ("510330.SH", "华夏沪深300ETF"),
    ("159919.SZ", "嘉实沪深300ETF"),
    ("510050.SH", "华夏上证50ETF"),
    ("510500.SH", "南方中证500ETF"),
    ("512100.SH", "南方中证1000ETF"),
    ("159845.SZ", "华夏中证1000ETF"),
]
# 行业/主题对照池（排除"调仓换股": 宽基赎+科技申 = 内部挪腾而非离场）
SECTOR_POOL = [
    ("588000.SH", "科创50ETF"),
    ("159915.SZ", "创业板ETF"),
    ("512480.SH", "半导体ETF"),
]
# 行情池 = 核心池 + 行业池（金额口径需要价格: 份额×净值才能比较"等量/超量"）
PRICE_POOL = CORE_POOL + SECTOR_POOL

LOG_PATH = os.path.join(PROJECT_ROOT, "logs", "national_team.log")

# 份额单位: tushare fund_share 返回【万份】; akshare 交易所接口返回【份】→ 统一入库为万份。
# 2026-11-06 Hermes 审计发现: 初版回填未换算, 与tushare日更差1e4倍(会造成-99.99%假赎回)。
AKSHARE_SHARE_TO_WAN = 10000.0
os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler(LOG_PATH), logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("national_team_updater")

SCHEMA = """
CREATE TABLE IF NOT EXISTS etf_share (
    trade_date TEXT NOT NULL,
    ts_code    TEXT NOT NULL,
    name       TEXT,
    fd_share   REAL,          -- 基金份额(万份)
    PRIMARY KEY (trade_date, ts_code)
);
CREATE TABLE IF NOT EXISTS etf_daily (
    trade_date TEXT NOT NULL,
    ts_code    TEXT NOT NULL,
    open REAL, high REAL, low REAL, close REAL,
    pre_close REAL, pct_chg REAL, vol REAL, amount REAL,  -- amount: 千元
    PRIMARY KEY (trade_date, ts_code)
);
-- 2026-12-02: 份额抓取审计（source/data_date/fetched_at/rows/status/detail）。
-- 交易所与 Tushare 三处互补抓取必须能按 data_date 对齐，防止错日混写。
CREATE TABLE IF NOT EXISTS etf_share_ingest (
    source     TEXT NOT NULL,
    data_date  TEXT NOT NULL,
    fetched_at TEXT NOT NULL,
    rows       INTEGER,
    status     TEXT,
    detail     TEXT,
    PRIMARY KEY (source, data_date, fetched_at)
);
"""


def init_db(conn: sqlite3.Connection):
    conn.executescript(SCHEMA)
    conn.commit()


def _tushare_pro():
    import tushare as ts
    return ts.pro_api(config.TUSHARE_TOKEN)


def refresh_etf_share(pro, conn, end_date: str = None):
    """份额快照追加。fund_share 返回最近1-2日全市场数据 → 批量入库(幂等)。"""
    import pandas as pd
    end_date = end_date or datetime.now().strftime("%Y%m%d")
    start = (datetime.strptime(end_date, "%Y%m%d") - timedelta(days=7)).strftime("%Y%m%d")
    df = pro.fund_share(start_date=start, end_date=end_date)
    if df is None or df.empty:
        logger.warning("fund_share 返回空 (%s~%s)", start, end_date)
        return 0
    df["fd_share"] = pd.to_numeric(df["fd_share"], errors="coerce")
    pool = [c for c, _ in CORE_POOL + SECTOR_POOL]
    d = df[df["ts_code"].isin(pool)].dropna(subset=["fd_share"])
    names = dict(CORE_POOL + SECTOR_POOL)
    d["name"] = d["ts_code"].map(names).fillna("")
    before = {r[0] for r in conn.execute(
        "SELECT trade_date||'_'||ts_code FROM etf_share").fetchall()}
    # ── 单位守护(2026-11-06 Hermes): tushare fd_share = 万份;
    #    若与库内最近一期量级差 >10x → 单位/数据源不一致, 拒绝写入并报错(不静默)。
    new_rows, rejected = [], []
    for r in d.itertuples():
        key = f"{r.trade_date}_{r.ts_code}"
        if key in before:
            continue
        last = conn.execute(
            "SELECT fd_share FROM etf_share WHERE ts_code=? AND trade_date<? "
            "ORDER BY trade_date DESC LIMIT 1", (r.ts_code, str(r.trade_date))).fetchone()
        if last and last[0] and last[0] > 0:
            ratio = float(r.fd_share) / last[0]
            if ratio < 0.1 or ratio > 10:
                rejected.append((r.ts_code, r.trade_date, round(ratio, 4)))
                continue
        new_rows.append((str(r.trade_date), r.ts_code, r.name, float(r.fd_share)))
    if rejected:
        logger.error("etf_share 单位/量级校验失败, 已拒绝写入(疑单位不一致): %s", rejected[:5])
        raise ValueError(f"etf_share 量级异常 {len(rejected)} 行, 拒绝写入 — 检查数据源单位")
    conn.executemany(
        "INSERT OR IGNORE INTO etf_share VALUES (?,?,?,?)", new_rows)
    conn.commit()
    logger.info("etf_share: +%d 行 (窗口 %s~%s)", len(new_rows), start, end_date)
    return len(new_rows)


def refresh_etf_daily(pro, conn):
    """核心池日线行情增量补拉（从库内最新日期+1开始, 不重拉全历史）。"""
    today = datetime.now().strftime("%Y%m%d")
    total = 0
    for code, _name in PRICE_POOL:
        try:
            last = conn.execute(
                "SELECT max(trade_date) FROM etf_daily WHERE ts_code=?", (code,)).fetchone()[0]
            if last:
                start = (datetime.strptime(last, "%Y%m%d") + timedelta(days=1)).strftime("%Y%m%d")
            else:
                start = "20240101"
            if start > today:
                continue
            df = pro.fund_daily(ts_code=code, start_date=start, end_date=today)
            if df is None or df.empty:
                continue
            existing = {r[0] for r in conn.execute(
                "SELECT trade_date FROM etf_daily WHERE ts_code=?", (code,)).fetchall()}
            new_rows = [
                (str(r.trade_date), code, r.open, r.high, r.low, r.close,
                 r.pre_close, r.pct_chg, r.vol, r.amount)
                for r in df.itertuples() if str(r.trade_date) not in existing
            ]
            conn.executemany(
                "INSERT OR IGNORE INTO etf_daily VALUES (?,?,?,?,?,?,?,?,?,?)", new_rows)
            total += len(new_rows)
        except Exception as e:
            logger.error("fund_daily %s 失败: %s", code, str(e)[:80])
    conn.commit()
    logger.info("etf_daily: +%d 行 (行情池%d只)", total, len(PRICE_POOL))
    return total


def backfill_history(conn):
    """一次性历史回填(~60交易日)。

    SSE(沪市): akshare fund_etf_scale_sse(date) 按日快照 → 逐日循环
    SZSE(深市): akshare fund_scale_daily_szse(start,end) 区间一次拉取
    仅覆盖 CORE_POOL + SECTOR_POOL, 不拉全市场。
    """
    import akshare as ak
    import pandas as pd

    end = datetime.now()
    days = []
    d = end
    while len(days) < 90 and d > end - timedelta(days=140):
        if d.weekday() < 5:
            days.append(d.strftime("%Y%m%d"))
        d -= timedelta(days=1)
    # 倒序: 老→新
    days = sorted(set(days))

    sse_codes = {c for c, _ in CORE_POOL + SECTOR_POOL if c.endswith(".SH")}
    szse_codes = {c[:6] for c, _ in CORE_POOL + SECTOR_POOL if c.endswith(".SZ")}
    names = dict(CORE_POOL + SECTOR_POOL)

    # ── SZSE: 区间一次拉取 ──
    try:
        start8 = days[0]
        df_sz = ak.fund_scale_daily_szse(start_date=start8, end_date=days[-1])
        if df_sz is not None and not df_sz.empty:
            col_code, col_share, col_name = "基金代码", "基金份额", "基金简称"
            d2 = df_sz[df_sz[col_code].astype(str).isin(szse_codes)].copy()
            d2["fd_share"] = pd.to_numeric(d2[col_share], errors="coerce") / AKSHARE_SHARE_TO_WAN
            rows = [
                (str(r.日期)[:10].replace("-", ""), f"{r.基金代码}.SZ",
                 names.get(f"{r.基金代码}.SZ", r.基金简称), float(r.fd_share))
                for r in d2.dropna(subset=["fd_share"]).itertuples()
            ]
            conn.executemany("INSERT OR IGNORE INTO etf_share VALUES (?,?,?,?)", rows)
            logger.info("回填 SZSE: %d 行", len(rows))
    except Exception as e:
        logger.warning("SZSE 回填失败(不阻塞): %s", str(e)[:100])

    # ── SSE: 逐日快照 ──
    sse_rows = []
    for day in days:
        try:
            df_s = ak.fund_etf_scale_sse(date=day)
            if df_s is None or df_s.empty:
                continue
            c6 = {c[:6] for c in sse_codes}
            d3 = df_s[df_s["基金代码"].astype(str).isin(c6)].copy()
            d3["fd_share"] = pd.to_numeric(d3["基金份额"], errors="coerce") / AKSHARE_SHARE_TO_WAN
            for r in d3.dropna(subset=["fd_share"]).itertuples():
                full_code = f"{r.基金代码}.SH"
                sse_rows.append((day, full_code, names.get(full_code, r.基金简称), float(r.fd_share)))
        except Exception as e:
            logger.warning("SSE %s 快照失败(跳过): %s", day, str(e)[:80])
    conn.executemany("INSERT OR IGNORE INTO etf_share VALUES (?,?,?,?)", sse_rows)
    logger.info("回填 SSE: %d 行 (%d个交易日)", len(sse_rows), len(days))
    conn.commit()


def verify(conn):
    """数据层日检: 新鲜度 + 缺口 + 最新期核心池完整性。返回 bool(True=通过)。

    2026-12-02 Claude 加固:
      · 原版只用 etf_share 自身 max 作缺口窗口上界 → 整条链路停更时窗口跟着停,
        "停更一周" 也永远无缺口, 检查空转。现改为以 sw_index_daily(行情日历)为准。
      · 上交所份额 T+1 晚间发布(官方 23:00 / Tushare 次日 08:30), data_refresh 00:10
        采集 → etf_share 结构性落后行情最新日 1 个交易日。期望 = 倒数第 2 个行情日。
      · 退出码非零: cron/调用方才能感知失败(原 verify 恒 exit 0)。
    """
    ok = True
    for t in ("etf_share", "etf_daily"):
        row = conn.execute(
            f"SELECT max(trade_date), count(*) FROM {t}").fetchone()
        print(f"{t}: latest={row[0]} rows={row[1]}")

    # ── 1) 新鲜度: 行情日历(sw_index_daily)倒数第 2 个交易日 ──
    cal_desc = [r[0] for r in conn.execute(
        "SELECT DISTINCT trade_date FROM sw_index_daily ORDER BY trade_date DESC LIMIT 40")]
    max_d = conn.execute("SELECT max(trade_date) FROM etf_share").fetchone()[0]
    if not max_d:
        logger.error("⚠️ etf_share 表为空 — 数据层未初始化")
        return False
    if len(cal_desc) >= 2:
        expected = cal_desc[1]
        if max_d < expected:
            logger.error("⚠️ etf_share 新鲜度不足: latest=%s < 期望=%s "
                         "(行情最新=%s, 允许 1 日结构性滞后)",
                         max_d, expected, cal_desc[0])
            ok = False
        else:
            logger.info("etf_share 新鲜度: latest=%s ≥ 期望=%s (行情最新=%s)",
                        max_d, expected, cal_desc[0])

    # ── 2) 缺口: 最近30个行情日, 最新1日可能尚在发布窗口, 其余必须齐全 ──
    #    fund_share 是快照型接口, 漏一天即永久缺失(需 --backfill 补)
    cal30 = cal_desc[:30]
    if len(cal30) > 1:
        have = {r[0] for r in conn.execute(
            "SELECT DISTINCT trade_date FROM etf_share WHERE trade_date>=?",
            (cal30[-1],))}
        missing = sorted(d for d in cal30[1:] if d not in have)
        if missing:
            logger.error("⚠️ etf_share 缺口 %d 天: %s", len(missing), missing[:10])
            ok = False
        else:
            logger.info("etf_share 缺口检测: 最近%d个交易日无缺失", len(cal30) - 1)

    # ── 3) 最新一期核心池完整性(部分写入会让信号静默降级) ──
    core_codes = [c for c, _ in CORE_POOL]
    ph = ",".join("?" * len(core_codes))
    have_core = {r[0] for r in conn.execute(
        f"SELECT ts_code FROM etf_share WHERE trade_date=? AND ts_code IN ({ph})",
        (max_d, *core_codes))}
    missing_core = [c for c in core_codes if c not in have_core]
    if missing_core:
        logger.error("⚠️ etf_share 最新日 %s 核心池缺 %d 只: %s",
                     max_d, len(missing_core), missing_core)
        ok = False
    else:
        logger.info("etf_share 核心池: %s 完整 (%d只)", max_d, len(core_codes))
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backfill", action="store_true", help="一次性历史回填")
    ap.add_argument("--verify", action="store_true", help="仅检查新鲜度")
    args = ap.parse_args()

    conn = sqlite3.connect(DB_PATH)
    init_db(conn)

    if args.verify:
        ok = verify(conn)
        conn.close()
        sys.exit(0 if ok else 2)

    pro = _tushare_pro()
    if args.backfill:
        backfill_history(conn)
    refresh_etf_share(pro, conn)
    refresh_etf_daily(pro, conn)
    ok = verify(conn)
    conn.close()
    # 2026-12-02: 有滞后/缺口 → 非零退出, cron 日志与调用方可感知
    sys.exit(0 if ok else 2)


if __name__ == "__main__":
    main()
