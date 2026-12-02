#!/usr/bin/env python3
"""install_national_team.py — 国家队雷达模块 · 幂等安装/自检器

用途:
  · 新机器/迁移后一键安装（依赖 → 建表 → 回填 → 校验 → 集成检查）
  · 日常自检（默认 --check，不写任何数据）

用法:
  python3 data/install_national_team.py                 # 只检查（默认）
  python3 data/install_national_team.py --apply         # 执行安装（幂等）
  python3 data/install_national_team.py --apply --install-deps   # 缺依赖时pip安装
  python3 data/install_national_team.py --apply --backfill       # 空库时一次性回填历史

退出码: 0=全部通过 / 1=有未通过项
"""
import argparse
import importlib
import os
import sqlite3
import subprocess
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, PROJECT_ROOT)

REQUIRED = [("tushare", "tushare"), ("akshare", "akshare"), ("pandas", "pandas")]
MIN_ROWS = 100          # etf_share 至少这么多行才算"已回填"
MIN_DAYS = 20           # 至少覆盖这么多交易日



def check(label, ok, detail=""):
    print(f"  {'✅' if ok else '❌'} {label}" + (f" — {detail}" if detail else ""))
    return ok


def check_deps(install=False):
    ok_all = True
    missing = []
    for mod, pkg in REQUIRED:
        try:
            m = importlib.import_module(mod)
            ver = getattr(m, "__version__", "?")
            ok_all &= check(f"依赖 {pkg}", True, f"v{ver}")
        except ImportError:
            missing.append(pkg)
            ok_all &= check(f"依赖 {pkg}", False, "未安装")
    if missing and install:
        print(f"  → pip install {' '.join(missing)}")
        r = subprocess.run([sys.executable, "-m", "pip", "install", *missing],
                           capture_output=True, text=True)
        ok_all = r.returncode == 0
        if not ok_all:
            print("    pip 安装失败:", r.stderr.strip()[-300:])
    return ok_all


def check_token():
    try:
        import config
        tok = getattr(config, "TUSHARE_TOKEN", "")
        return check("TUSHARE_TOKEN", bool(tok), "已配置" if tok else "config.py 中为空")
    except Exception as e:
        return check("TUSHARE_TOKEN", False, f"读取 config 失败: {e}")


def check_db(apply=False, backfill=False):
    from data.national_team_updater import init_db, DB_PATH
    ok_all = check("数据库文件", os.path.exists(DB_PATH), DB_PATH)
    if not os.path.exists(DB_PATH):
        return False

    conn = sqlite3.connect(DB_PATH)
    try:
        if apply:
            init_db(conn)          # CREATE TABLE IF NOT EXISTS → 幂等
        have = {r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name IN ('etf_share','etf_daily')")}
        ok_all &= check("数据表 etf_share/etf_daily", have == {"etf_share", "etf_daily"},
                        f"已存在 {sorted(have)}" if have else "缺失(用 --apply 创建)")

        if "etf_share" in have:
            rows, days = conn.execute(
                "SELECT count(*), count(DISTINCT trade_date) FROM etf_share").fetchone()
            ok_all &= check("份额历史", rows >= MIN_ROWS and days >= MIN_DAYS,
                            f"{rows} 行 / {days} 个交易日（要求≥{MIN_ROWS}行且≥{MIN_DAYS}日）")
            if apply and (rows == 0 or backfill):
                from data.national_team_updater import backfill_history
                print("  → 执行历史回填（可能耗时数分钟）")
                backfill_history(conn)
                rows, days = conn.execute(
                    "SELECT count(*), count(DISTINCT trade_date) FROM etf_share").fetchone()
                ok_all &= check("回填后份额历史", rows >= MIN_ROWS, f"{rows} 行 / {days} 日")
        if "etf_daily" in have:
            rows = conn.execute("SELECT count(*) FROM etf_daily").fetchone()[0]
            ok_all &= check("ETF行情", rows > 0, f"{rows} 行")
    finally:
        conn.close()
    return ok_all


def check_db_freshness():
    """用 sw_index_daily 作交易日历检查最近30日缺口"""
    from data.national_team_updater import DB_PATH
    conn = sqlite3.connect(DB_PATH)
    try:
        max_d = conn.execute("SELECT max(trade_date) FROM etf_share").fetchone()[0]
        if not max_d:
            return check("份额新鲜度", False, "无数据")
        cal = [r[0] for r in conn.execute(
            "SELECT DISTINCT trade_date FROM sw_index_daily WHERE trade_date<=? "
            "ORDER BY trade_date DESC LIMIT 30", (max_d,))]
        have = {r[0] for r in conn.execute(
            "SELECT DISTINCT trade_date FROM etf_share WHERE trade_date<=?", (max_d,))}
        missing = [d for d in cal if d not in have]
        return check("份额新鲜度/缺口", not missing,
                     f"最新 {max_d}，最近{len(cal)}个交易日缺 {len(missing)} 天"
                     + (f" {missing[:5]}" if missing else ""))
    finally:
        conn.close()


def check_integration():
    ok = True
    p = os.path.join(PROJECT_ROOT, "data_refresh.py")
    src = open(p).read() if os.path.exists(p) else ""
    ok &= check("data_refresh.py 挂载 L6", "refresh_national_team" in src
                and "refresh_national_team()" in src, "refresh_national_team()")

    p2 = os.path.join(PROJECT_ROOT, "backtest", "v6_daily_report.py")
    src2 = open(p2).read() if os.path.exists(p2) else ""
    ok &= check("日报区块 国家队雷达", "国家队雷达" in src2 and "compute_national_team" in src2, "v6_daily_report.py")

    try:
        cron = subprocess.run(["crontab", "-l"], capture_output=True, text=True).stdout
    except Exception:
        cron = ""
    ok &= check("cron: data_refresh 00:10", "data_refresh.py" in cron, "")
    ok &= check("cron: v6 pipeline 02:45", "v6_daily_pipeline.py" in cron, "")
    # 2026-12-02 Claude: 数据层日检(新鲜度/缺口/核心池完整性), 工作日 08:35
    ok &= check("cron: national_team --verify 08:35",
                "national_team_updater.py --verify" in cron, "")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="执行安装（建表/必要时回填）")
    ap.add_argument("--install-deps", action="store_true", help="缺失依赖时 pip 安装")
    ap.add_argument("--backfill", action="store_true", help="强制执行历史回填")
    ap.add_argument("--db", help="指定数据库路径（测试/多库用，默认 config.DB_PATH）")
    args = ap.parse_args()

    if args.db:
        import data.national_team_updater as _up
        _up.DB_PATH = args.db
        print(f"（使用指定数据库: {args.db}）")

    mode = "安装(--apply)" if args.apply else "自检(--check)"
    print(f"═══ 国家队雷达模块 · {mode} ═══")
    results = []
    print("\n[1/4] Python 依赖")
    results.append(check_deps(args.install_deps))
    print("\n[2/4] 凭证")
    results.append(check_token())
    print("\n[3/4] 数据库")
    results.append(check_db(args.apply, args.backfill))
    results.append(check_db_freshness())
    print("\n[4/4] 管道集成")
    results.append(check_integration())

    ok = all(results)
    print("\n" + ("✅ 全部通过 — 模块已就绪" if ok else "❌ 存在未通过项 — 见上方 ❌"))
    if args.apply and ok:
        print("下一步: 手动跑一次 "
              "`~/miniforge3/bin/python3.13 data/national_team_updater.py` 验证取数链路")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
