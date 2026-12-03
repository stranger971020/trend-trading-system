#!/usr/bin/env python3
"""
national_team_intraday.py — 国家队盘中活动代理（成交额 / 溢价 / 广度）

定位：**代理信号，不是份额净申赎**。
  · 真正的 ETF 份额盘中拿不到：交易所 T 日份额要等收盘后晚间（沪 ~22:17 / 深 ~23:17）。
  · 本脚本用「核心宽基 ETF 当日累计成交额 / 过去 20 日同时段基线」+「价格/当日 VWAP」
    +「价格/IOPV 溢价」+「核心池广度」+「连续 2 次确认」判断大额资金是流入还是流出。
  · 主方向判据 = 价格/VWAP（买盘把成交价推高、卖盘压低）；溢价与涨跌幅做确认。
  · 只能回答"是否异常活跃、方向偏多/偏空"，不能回答"国家队净申购了多少"，
    也无法区分国家队 / 其他机构 / 市场普涨。

数据源（全部免费、零鉴权）：
  · 腾讯实时行情 qt.gtimg.cn：价格、当日累计成交额、IOPV(字段78)、涨跌幅
  · 腾讯 m30 分钟线 ifzq.gtimg.cn：过去 ~41 个交易日的 30 分钟 K 线，构建同时段基线
  · 成交额 = 量(手) × 100 × 均价；实测 m30 汇总与实时累计一致（510300: 17.913 vs 17.912 亿）
  · IOPV 校验：腾讯字段78 与上交所实时快照 / 深交所 netValue 一致（510300 4.1498）

推送策略（2026-12-03 改为每半小时一条）：
  · 每个时点（10:00/10:30/11:00/11:30/13:30/14:00/14:30/15:00）各推一条，
    共 8 条/日；方向变化加 🚨，不再只推状态变化。
  · 原始信号需连续 2 次（约 30 分钟）同向才确认；单次异常只记快照。
  · 数据连续 3 次不足 → 推一条数据告警（当天一次）。
  · 新浪 ETF 超大单排行作为交叉验证（仅覆盖上榜 ETF，不是全池/全市场合计）。

用法：
  python3 analysis/national_team_intraday.py                # 盘中一次检查（cron 调用）
  python3 analysis/national_team_intraday.py --force --dry-run --json   # 非盘中测试
  python3 analysis/national_team_intraday.py --selftest     # 分类/状态机自检
  python3 analysis/national_team_intraday.py --print-msg    # 打印本轮将推送的消息

── Changelog ──
# 2026-12-02 Claude: 初版 — 国家队盘中活动代理
#   · 池 = analysis.national_team.CORE_POOL(8) + SECTOR_POOL(3)；核心池定广度，行业池仅展示。
#   · 基线 = 腾讯 m30 过去 20 个交易日同时段累计成交额（按 30 分钟边界对齐）。
#   · 异常 = 当日累计/基线均值 ≥2x，或 z≥2 且倍数≥1.5；广度≥3 只才算系统性。
#   · 方向 = 中位溢价/中位涨跌辅助判「疑似托市 / 疑似打压 / 方向不明」。
#   · 状态机：连续 2 次确认；只在 confirmed 变化时推送，不推心跳。
#   · 独立于 intraday/monitor.py 的全市场主力资金心跳，不混口径。
# 2026-12-03 Claude: 每半小时推送 + 新浪超大单交叉验证
#   · 推送从「仅状态变化」改为每个时点一条（8 条/日），方向变化仍加 🚨。
#   · 新增 fetch_sina_main_flow(): 新浪 MoneyFlow 排行 r0_net top100 双向，
#     过滤 8 核心池；只覆盖上榜 ETF，输出覆盖数，禁止当成全池合计。
#     东财分钟/日频主力流当前空响应，新浪排行是零鉴权的真实净额补充。
#   · state.last_sina_flow 保存上一时点，同口径 ETF 计算 30min Δ。
─────────────
"""
from __future__ import annotations

import argparse
import html
import json
import logging
import os
import statistics
import sys
import urllib.request
from datetime import datetime

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from analysis.national_team import CORE_POOL, SECTOR_POOL  # noqa: E402

LOG_PATH = os.path.join(PROJECT_ROOT, "logs", "national_team_intraday.log")
SNAP_PATH = os.path.join(PROJECT_ROOT, "logs", "national_team_intraday.jsonl")
STATE_PATH = os.path.expanduser("~/.hermes/state/national_team_intraday.json")
BASELINE_PATH = os.path.expanduser("~/.hermes/state/national_team_intraday_baseline.json")

# ── 阈值（可按需调）──
ABNORMAL_RATIO = 1.8       # 当日累计成交额 ≥ 同时段基线均值的 1.8 倍（主力代理更敏感）
ABNORMAL_Z = 2.0           # 或 z ≥ 2σ ...
ABNORMAL_RATIO_FLOOR = 1.4 # ... 且倍数不低于 1.4（防低方差日误报）
MIN_BREADTH = 3            # 核心池至少 3 只同向异常才算系统性
CONFIRM_STREAK = 2         # 连续 2 次（约 30 分钟）确认
MAX_PUSH_PER_DAY = 8
MIN_BASELINE_DAYS = 5
BASELINE_DAYS = 20
PREMIUM_SUPPORT = -0.05    # 中位溢价 ≥ -0.05% 视为不弱
PREMIUM_PRESSURE_MAX = 0.05  # 流出方向：中位溢价不能明显为正（≤ +0.05%）
PVW_EPS = 0.05             # 价格/VWAP 偏离阈值（%）：主方向判据
CHG_PRESSURE = -0.30
DATA_FAIL_ALERT = 3

os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
os.makedirs(os.path.dirname(STATE_PATH), exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler(LOG_PATH), logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("national_team_intraday")

VERDICT_LABEL = {
    "SUSPECTED_SUPPORT": ("🟢", "疑似流入/托市"),
    "SUSPECTED_PRESSURE": ("🔴", "疑似流出/打压"),
    "ABNORMAL": ("🟠", "异常放量（方向不明）"),
    "NORMAL": ("⚪", "无系统性异常"),
    "DATA_INSUFFICIENT": ("⚠️", "数据不足"),
}
MAIN_LABEL = {
    "SUSPECTED_SUPPORT": "流入/托市",
    "SUSPECTED_PRESSURE": "流出/打压",
    "ABNORMAL": "方向不明",
    "NORMAL": "中性",
    "DATA_INSUFFICIENT": "数据不足",
}


# ────────────────────────────── 数据源 ──────────────────────────────
def _http_get(url: str, headers: dict | None = None, timeout: int = 15) -> bytes:
    req = urllib.request.Request(url, headers=headers or {"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def _symbol(code: str) -> str:
    return ("sh" if code.endswith(".SH") else "sz") + code[:6]


def fetch_quotes(codes: list[str]) -> dict[str, dict]:
    """腾讯实时行情：价格/累计成交额/IOPV/涨跌幅。"""
    url = "https://qt.gtimg.cn/q=" + ",".join(_symbol(c) for c in codes)
    raw = _http_get(url, {"User-Agent": "Mozilla/5.0"}).decode("gbk", errors="replace")
    out: dict[str, dict] = {}
    for line in raw.split(";"):
        if '"' not in line or "=" not in line:
            continue
        key = line.split("=")[0].split("_")[-1]          # sh510300
        vals = line.split('"')[1].split("~")
        if len(vals) < 82:
            continue
        code = f"{key[2:8]}.{'SH' if key.startswith('sh') else 'SZ'}"
        try:
            price = float(vals[3])
            amount_wan = float(vals[37])              # 字段37: 成交额(万元)
            amount_yi = amount_wan / 1e4              # 亿
            volume_hand = float(vals[36]) if vals[36] else 0.0  # 字段36: 成交量(手)
        except (TypeError, ValueError):
            continue
        if price <= 0:
            continue
        # 当日 VWAP = 成交额(万元)*1e4 / (成交量(手)*100) = 成交额万*100/成交量手
        vwap = (amount_wan * 100.0 / volume_hand) if volume_hand > 0 else None
        iopv = None
        try:
            if vals[78] and float(vals[78]) > 0:
                iopv = float(vals[78])
        except (TypeError, ValueError):
            pass
        try:
            chg = float(vals[32])
        except (TypeError, ValueError):
            chg = None
        out[code] = {
            "name": vals[1],
            "price": price,
            "amount_yi": amount_yi,
            "amount_wan": amount_wan,
            "volume_hand": volume_hand,
            "vwap": vwap,
            "chg_pct": chg,
            "iopv": iopv,
            "ts": vals[30],
        }
    return out


def fetch_sina_main_flow() -> dict | None:
    """新浪超大单排行（r0_net）→ 核心 ETF 的真实主力净额（排行覆盖）。

    2026-12-03: 东财分钟/日频主力流在本网络空响应；新浪
    `MoneyFlow.ssl_bkzj_ssggzj` 排行可免 Key 使用，且包含 ETF。
    取 r0_net（超大单）top100 流入/流出，过滤 8 核心池；只覆盖上榜 ETF，
    不是全池合计，也不是全市场合计。单位：亿元（当日累计）。
    """
    import urllib.parse
    want = {c[:6]: (c, n) for c, n in CORE_POOL}
    out: dict[str, dict] = {}
    for asc in (0, 1):
        try:
            params = urllib.parse.urlencode(
                {"page": 1, "num": 100, "sort": "r0_net", "asc": asc})
            url = ("https://vip.stock.finance.sina.com.cn/quotes_service/"
                   "api/json_v2.php/MoneyFlow.ssl_bkzj_ssggzj?" + params)
            req = urllib.request.Request(url, headers={
                "User-Agent": "Mozilla/5.0",
                "Referer": "https://finance.sina.com.cn/"})
            raw = urllib.request.urlopen(req, timeout=8).read().decode(
                "utf-8", "replace")
            rows = json.loads(raw)
        except Exception as e:  # noqa: BLE001
            logger.warning("新浪主力流 asc=%s 失败: %s", asc, str(e)[:80])
            continue
        for row in rows:
            code = str(row.get("symbol", ""))[2:]
            if code not in want:
                continue
            try:
                r0 = float(row.get("r0_net") or 0) / 1e8
                total = float(row.get("netamount") or 0) / 1e8
            except (TypeError, ValueError):
                continue
            out[code] = {
                "code": code, "name": want[code][1] or row.get("name"),
                "r0_net_yi": round(r0, 2), "net_yi": round(total, 2),
            }
    if not out:
        return None
    vals = list(out.values())
    return {
        "items": out, "covered_core": len(out), "total_core": len(CORE_POOL),
        "sum_yi": round(sum(v["r0_net_yi"] for v in vals), 2),
        "top_in": sorted([v for v in vals if v["r0_net_yi"] > 0],
                         key=lambda x: -x["r0_net_yi"])[:3],
        "top_out": sorted([v for v in vals if v["r0_net_yi"] < 0],
                          key=lambda x: x["r0_net_yi"])[:3],
    }


def _bar_amount_yi(bar: list) -> float:
    """单根 m30 bar → 成交额(亿) = 量(手) × 100 × 均价 / 1e8。"""
    try:
        o, c, h, l, vol = (float(bar[1]), float(bar[2]), float(bar[3]),
                           float(bar[4]), float(bar[5]))
    except (IndexError, TypeError, ValueError):
        return 0.0
    if vol <= 0:
        return 0.0
    return vol * 100 * ((o + c + h + l) / 4) / 1e8


def fetch_m30(code: str) -> list[list]:
    url = (f"https://ifzq.gtimg.cn/appstock/app/kline/mkline"
           f"?param={_symbol(code)},m30,,320")
    raw = _http_get(url, {"User-Agent": "Mozilla/5.0",
                          "Referer": "https://gu.qq.com/"}).decode("utf-8", errors="replace")
    data = json.loads(raw).get("data", {}).get(_symbol(code), {})
    return data.get("m30") or []


def _cum_by_label(bars: list[list]) -> dict[str, float]:
    """同一交易日的 bars → 每个 m30 边界上的累计成交额(亿)。"""
    out: dict[str, float] = {}
    cum = 0.0
    for b in sorted(bars, key=lambda x: x[0]):
        cum += _bar_amount_yi(b)
        out[str(b[0])[8:12]] = round(cum, 4)
    return out


def build_baseline(codes: list[str], today: str) -> dict:
    """按 30 分钟边界构建过去 20 日同时段累计成交额基线。"""
    result: dict[str, dict] = {}
    for code in codes:
        try:
            bars = fetch_m30(code)
        except Exception as e:  # noqa: BLE001
            logger.warning("m30 抓取失败 %s: %s", code, str(e)[:100])
            result[code] = {}
            continue
        by_date: dict[str, list[list]] = {}
        for b in bars:
            d = str(b[0])[:8]
            if d == today or len(str(b[0])) < 12:
                continue
            by_date.setdefault(d, []).append(b)
        dates = sorted(by_date)[-BASELINE_DAYS:]
        per_label: dict[str, list[float]] = {}
        for d in dates:
            cum = _cum_by_label(by_date[d])
            for label, v in cum.items():
                per_label.setdefault(label, []).append(v)
        stats = {}
        for label, vals in per_label.items():
            if len(vals) < MIN_BASELINE_DAYS:
                continue
            stats[label] = {
                "mean": round(statistics.fmean(vals), 4),
                "std": round(statistics.pstdev(vals), 4),
                "n": len(vals),
            }
        result[code] = stats
        logger.info("基线 %s: %d 个边界 × %d 日", code, len(stats),
                    max((s["n"] for s in stats.values()), default=0))
    return result


def load_baseline(codes: list[str], today: str) -> dict:
    try:
        with open(BASELINE_PATH, encoding="utf-8") as f:
            cached = json.load(f)
        if cached.get("built_date") == today and cached.get("codes") == codes:
            logger.info("基线: 使用当日缓存")
            return cached.get("baseline") or {}
    except Exception:  # noqa: BLE001
        pass
    logger.info("基线: 当日首次构建（%d 只 ETF）", len(codes))
    baseline = build_baseline(codes, today)
    try:
        with open(BASELINE_PATH, "w", encoding="utf-8") as f:
            json.dump({"built_date": today, "codes": codes, "baseline": baseline},
                      f, ensure_ascii=False)
    except Exception as e:  # noqa: BLE001
        logger.warning("基线缓存写入失败: %s", e)
    return baseline


# ────────────────────────────── 计算 ──────────────────────────────
def current_label(now: datetime) -> str | None:
    """当前已完成的 m30 边界（bar 标签为区间结束时刻）。"""
    t = now.hour * 60 + now.minute
    if t < 600 or t > 910:
        return None
    if t <= 629:
        return "1000"
    if t <= 659:
        return "1030"
    if t <= 689:
        return "1100"
    if t <= 719:
        return "1130"
    if t < 810:                 # 午休：沿用 11:30
        return "1130"
    if t <= 839:
        return "1330"
    if t <= 869:
        return "1400"
    if t <= 899:
        return "1430"
    return "1500"


def in_session(now: datetime) -> bool:
    t = now.hour * 60 + now.minute
    return (600 <= t <= 695) or (810 <= t <= 910)


def compute_rows(quotes: dict, baseline: dict, label: str) -> tuple[list, list]:
    def _one(code: str, name: str) -> dict:
        q = quotes.get(code)
        stats = (baseline.get(code) or {}).get(label)
        if not q or not stats:
            return {"code": code, "name": name, "missing": True}
        mean, std = stats["mean"], stats["std"]
        ratio = round(q["amount_yi"] / mean, 2) if mean > 0 else None
        z = round((q["amount_yi"] - mean) / max(std, 0.1), 2)
        premium = (round((q["price"] / q["iopv"] - 1) * 100, 3)
                   if q.get("iopv") else None)
        # 价格相对当日 VWAP：>0 = 尾盘/盘中成交价高于均价（偏买），<0 = 偏卖
        pvw = (round((q["price"] / q["vwap"] - 1) * 100, 3)
               if q.get("vwap") else None)
        abnormal = (ratio is not None and
                    (ratio >= ABNORMAL_RATIO or
                     (z >= ABNORMAL_Z and ratio >= ABNORMAL_RATIO_FLOOR)))
        return {
            "code": code, "name": name, "missing": False,
            "amount_yi": round(q["amount_yi"], 2),
            "baseline_yi": mean, "ratio": ratio, "z": z,
            "premium_pct": premium, "chg_pct": q["chg_pct"],
            "price_vs_vwap_pct": pvw, "abnormal": abnormal,
        }
    core = [_one(c, n) for c, n in CORE_POOL]
    sector = [_one(c, n) for c, n in SECTOR_POOL]
    return core, sector


def _pct(v) -> str:
    return f"{v:+.2f}%" if isinstance(v, (int, float)) else "—"


def build_summary(result: dict, confirmed: str, changed: bool = False) -> str:
    """盘中每半小时更新：方向 + 广度 + 价量指标；方向变化加 🚨。"""
    m = result.get("metrics") or {}
    label = MAIN_LABEL.get(confirmed, confirmed)
    slot = {"1000": "10:00", "1030": "10:30", "1100": "11:00",
            "1130": "午间 11:30", "1330": "13:30", "1400": "14:00",
            "1430": "14:30", "1500": "收盘 15:00"}.get(
                str(result.get("label")), str(result.get("label", "")))
    head = "🚨 <b>方向变化</b> | " if changed else ""
    lines = [
        f"{head}📈 <b>盘中主力资金代理</b> | {result.get('date','')} {slot}",
        f"方向：<b>{label}</b>（核心池异常放量 {m.get('breadth', 0)}/{len(CORE_POOL)}）",
        f"中位倍数 {(m.get('median_ratio') or 0):.1f}x | 价格/VWAP {_pct(m.get('median_pvw'))}"
        f" | 溢价 {_pct(m.get('median_premium'))} | 涨跌 {_pct(m.get('median_chg'))}",
    ]
    if confirmed in ("SUSPECTED_SUPPORT", "SUSPECTED_PRESSURE", "ABNORMAL"):
        top = sorted([r for r in result.get("core", []) if not r.get("missing")],
                     key=lambda r: -(r.get("ratio") or 0))[:4]
        detail = " · ".join(
            f"{html.escape(str(r.get('name')))} {r.get('ratio'):.1f}x"
            for r in top if r.get("ratio"))
        if detail:
            lines.insert(2, f"核心异常：{detail}")
    sf = result.get("sina_flow") or {}
    if sf.get("items"):
        lines.append(
            f"📊 新浪超大单（ETF 排行覆盖 {sf.get('covered_core', 0)}/"
            f"{sf.get('total_core', len(CORE_POOL))}，非全池合计）："
            f"{sf.get('sum_yi', 0):+.2f}亿")
        for tag, key in (("流入", "top_in"), ("流出", "top_out")):
            picked = sf.get(key) or []
            if picked:
                lines.append(f"　{tag}：" + " · ".join(
                    f"{html.escape(str(v.get('name') or v.get('code')))} "
                    f"{v['r0_net_yi']:+.2f}" for v in picked))
        if sf.get("delta_yi") is not None:
            lines.append(
                f"　30min Δ（同口径 {sf.get('delta_coverage', 0)} 只）："
                f"{sf['delta_yi']:+.2f}亿")
        lines.append("　※ 仅上榜 ETF 的当日累计超大单，排行口径；"
                     "不是全市场或全池合计")
    lines.append("⚠️ 价量代理（ETF 成交额/价格vs VWAP/溢价/广度），"
                 "不是订单流或份额净申赎；东财分钟资金流不可用时以此为准")
    return "\n".join(lines)


def _median(vals: list[float]) -> float | None:
    vals = [v for v in vals if v is not None]
    return round(statistics.median(vals), 3) if vals else None


def classify(core: list[dict]) -> tuple[str, dict]:
    valid = [r for r in core if not r.get("missing") and r.get("ratio") is not None]
    act = [r for r in valid if r.get("abnormal")]
    breadth = len(act)
    # 方向看「异常放量的那几只」，不被安静 ETF 稀释；未达广度阈值时看全体
    focus = act if breadth >= MIN_BREADTH else valid
    metrics = {
        "valid_core": len(valid),
        "breadth": breadth,
        "median_ratio": _median([r["ratio"] for r in focus]),
        "median_premium": _median([r.get("premium_pct") for r in focus]),
        "median_pvw": _median([r.get("price_vs_vwap_pct") for r in focus]),
        "median_chg": _median([r.get("chg_pct") for r in focus]),
        "abnormal_codes": [r["code"] for r in act],
    }
    if len(valid) < 5:
        return "DATA_INSUFFICIENT", metrics
    if breadth < MIN_BREADTH:
        return "NORMAL", metrics
    prem, pvw, chg = (metrics["median_premium"], metrics["median_pvw"],
                      metrics["median_chg"])
    # 主方向看价格/VWAP（买盘把成交价推高/卖盘压低），溢价与涨跌幅做确认。
    support = ((pvw is None or pvw >= PVW_EPS)
               and (prem is None or prem >= PREMIUM_SUPPORT)
               and (chg is None or chg >= CHG_PRESSURE))
    pressure = ((pvw is not None and pvw <= -PVW_EPS)
                and (prem is None or prem <= PREMIUM_PRESSURE_MAX)
                and (chg is None or chg <= CHG_PRESSURE))
    if support:
        return "SUSPECTED_SUPPORT", metrics
    if pressure:
        return "SUSPECTED_PRESSURE", metrics
    return "ABNORMAL", metrics


# ────────────────────────────── 状态 / 推送 ──────────────────────────────
def load_state(today: str) -> dict:
    try:
        with open(STATE_PATH, encoding="utf-8") as f:
            state = json.load(f)
    except Exception:  # noqa: BLE001
        state = {}
    if state.get("date") != today:
        state = {
            "date": today, "raw": None, "streak": 0, "confirmed": "NORMAL",
            "last_pushed": None, "last_pushed_at": None, "push_count": 0,
            "data_fail_streak": 0, "data_alerted": False,
            "last_run": None, "last_label": None, "last_summary_date": None,
            "last_summary_slot": None, "last_sina_flow": None,
        }
    return state


def save_state(state: dict) -> None:
    os.makedirs(os.path.dirname(STATE_PATH), exist_ok=True)
    with open(STATE_PATH, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False)


def append_snapshot(rec: dict) -> None:
    os.makedirs(os.path.dirname(SNAP_PATH), exist_ok=True)
    with open(SNAP_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def push_telegram(text: str) -> bool:
    try:
        from notify.telegram_sender import send_single_message
        return bool(send_single_message(text, parse_mode="HTML"))
    except Exception as e:  # noqa: BLE001
        logger.error("Telegram 推送异常: %s", e)
        return False


def build_message(result: dict, confirmed: str, streak: int, previous: str | None) -> str:
    icon, label = VERDICT_LABEL[confirmed]
    lines = [
        f"🏛️ <b>国家队/主力资金盘中代理</b> | {result['date']} {result['time']} · {result['label']}边界",
        f"{icon} <b>{label}</b>（主力资金代理 · 连续 {streak} 次确认）",
    ]
    m = result["metrics"]
    if confirmed != "NORMAL":
        top = sorted([r for r in result["core"] if not r.get("missing")],
                     key=lambda r: -(r.get("ratio") or 0))[:4]
        detail = " · ".join(
            f"{html.escape(r['name'])} {r['ratio']:.1f}x" for r in top if r.get("ratio"))
        lines.append(f"核心池异常放量 <b>{m['breadth']}/{len(CORE_POOL)}</b>：{detail}")
        prem = m.get("median_premium")
        pvw = m.get("median_pvw")
        chg = m.get("median_chg")
        detail = [f"中位倍数 {(m.get('median_ratio') or 0):.1f}x"]
        if pvw is not None:
            detail.append(f"价格/VWAP {pvw:+.2f}%")
        if prem is not None:
            detail.append(f"溢价 {prem:+.2f}%")
        if chg is not None:
            detail.append(f"涨跌 {chg:+.2f}%")
        lines.append(" | ".join(detail))
        sec = [r for r in result["sector"] if r.get("abnormal")]
        if sec:
            lines.append("行业/主题异动：" + " · ".join(
                f"{html.escape(r['name'])} {r['ratio']:.1f}x" for r in sec))
    else:
        prev_txt = (f"（此前 {VERDICT_LABEL.get(previous, ('', previous))[1]}）"
                    if previous and previous != "NORMAL" else "")
        lines.append(f"核心池异常放量已消退{prev_txt}")
        if m.get("breadth"):
            lines.append(f"当前广度 {m['breadth']}/{len(CORE_POOL)}，低于阈值 {MIN_BREADTH}")
    lines.append("⚠️ 价量代理：成交额/价格vs VWAP/溢价，不是订单流或份额净申赎；无法区分国家队与其他资金")
    return "\n".join(lines)


# ────────────────────────────── 自检 ──────────────────────────────
def selftest() -> int:
    def row(ratio, prem, chg, pvw, code="TEST"):
        return {"code": code, "ratio": ratio, "premium_pct": prem,
                "chg_pct": chg, "price_vs_vwap_pct": pvw,
                "missing": False, "abnormal": ratio >= ABNORMAL_RATIO}

    def core(n_bad, ratio=2.5, prem=0.1, chg=0.3, pvw=0.12):
        return [row(ratio, prem, chg, pvw) for _ in range(n_bad)] + \
               [row(1.0, 0.0, 0.0, 0.0) for _ in range(8 - n_bad)]

    cases = [
        ("4只异常+价量偏多", core(4), "SUSPECTED_SUPPORT"),
        ("4只异常+价量偏空", core(4, 2.5, -0.2, -0.5, -0.15),
         "SUSPECTED_PRESSURE"),
        ("4只异常+方向混合", core(4, 2.5, 0.0, -0.25, 0.0), "ABNORMAL"),
        ("2只异常", core(2), "NORMAL"),
        ("8只仅1.2x", core(8, 1.2, 0.1, 0.3, 0.1), "NORMAL"),
        ("数据不足", core(4)[:4], "DATA_INSUFFICIENT"),
    ]
    ok = True
    for name, rows, expected in cases:
        got, _ = classify(rows)
        mark = "✅" if got == expected else "❌"
        print(f"{mark} {name}: got={got} expected={expected}")
        ok &= got == expected
    # 状态机：连续 2 次确认
    state = {"date": "x", "raw": None, "streak": 0, "confirmed": "NORMAL",
             "last_pushed": None, "push_count": 0}
    seq = ["SUSPECTED_SUPPORT", "SUSPECTED_SUPPORT", "NORMAL", "NORMAL"]
    expected = ["NORMAL", "SUSPECTED_SUPPORT", "SUSPECTED_SUPPORT", "NORMAL"]
    for raw, exp in zip(seq, expected):
        if raw == state["raw"]:
            state["streak"] += 1
        else:
            state["raw"], state["streak"] = raw, 1
        if state["streak"] >= CONFIRM_STREAK:
            state["confirmed"] = raw
        mark = "✅" if state["confirmed"] == exp else "❌"
        print(f"{mark} state raw={raw}: confirmed={state['confirmed']} expected={exp}")
        ok &= state["confirmed"] == exp
    print("SELFTEST", "OK" if ok else "FAILED")
    return 0 if ok else 1


# ────────────────────────────── 主流程 ──────────────────────────────
def send_summary(args) -> int:
    """用今日最近一次盘中数据发一条主力资金代理总结（--summary）。"""
    today = datetime.now().strftime("%Y%m%d")
    state = load_state(today)
    if state.get("date") != today or not state.get("last_metrics"):
        print("今日无盘中数据，无法生成主力资金代理总结")
        return 0
    if state.get("last_summary_date") == today and not args.force:
        print("今日已发过盘中总结（--force 可重发）")
        return 0
    result = {"date": today, "label": state.get("last_label") or "",
              "metrics": state.get("last_metrics") or {},
              "sina_flow": state.get("last_sina_flow")}
    msg = build_summary(result, state.get("confirmed", "NORMAL"))
    print(msg)
    if args.dry_run or args.no_push:
        return 0
    if push_telegram(msg):
        state["last_summary_date"] = today
        save_state(state)
        print("✅ 盘中主力资金代理总结已推送")
    else:
        print("❌ 盘中主力资金代理总结推送失败")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="忽略交易时段守卫（测试用）")
    ap.add_argument("--dry-run", action="store_true", help="只计算/打印，不写状态、不快照、不推送")
    ap.add_argument("--json", action="store_true", help="输出 JSON")
    ap.add_argument("--no-push", action="store_true", help="不推送 Telegram")
    ap.add_argument("--print-msg", action="store_true", help="打印将推送的消息")
    ap.add_argument("--selftest", action="store_true", help="分类/状态机自检")
    ap.add_argument("--summary", action="store_true",
                    help="用今日最近一次盘中数据发一条主力资金代理总结")
    args = ap.parse_args()

    if args.selftest:
        return selftest()
    if args.summary:
        return send_summary(args)

    now = datetime.now()
    today = now.strftime("%Y%m%d")
    time_str = now.strftime("%H:%M")

    if not args.force:
        if now.weekday() >= 5:
            logger.info("⏸ 周末，跳过")
            return 0
        if not in_session(now):
            logger.info("⏸ %s 不在监控窗口，跳过", time_str)
            return 0

    codes = [c for c, _ in CORE_POOL + SECTOR_POOL]
    try:
        quotes = fetch_quotes(codes)
    except Exception as e:  # noqa: BLE001
        logger.error("实时行情抓取失败: %s", str(e)[:160])
        quotes = {}
    # 交易日/数据新鲜度守卫：行情时间戳必须是今天
    fresh = [q for q in quotes.values() if str(q.get("ts", ""))[:8] == today]
    if not quotes:
        logger.error("实时行情抓取失败 — 数据源异常")
        return 2
    if not fresh:
        ts_dates = sorted({str(q.get("ts", ""))[:8] for q in quotes.values() if q.get("ts")})
        logger.info("⏸ 行情时间戳非今日（%s）— 非交易日/未开盘，跳过",
                    ts_dates[-1] if ts_dates else "—")
        if not args.dry_run:
            state = load_state(today)
            state["last_run"] = now.isoformat(timespec="seconds")
            state["last_status"] = "non_trading"
            save_state(state)
        return 0

    baseline = load_baseline(codes, today)
    label = current_label(now)
    if label is None:
        logger.info("⏸ 无已完成 m30 边界（%s），跳过", time_str)
        return 0

    core, sector = compute_rows(quotes, baseline, label)
    verdict_raw, metrics = classify(core)

    result = {
        "date": today, "time": time_str, "label": label,
        "verdict_raw": verdict_raw, "metrics": metrics,
        "core": core, "sector": sector,
        "quotes_missing": [c for c, _ in CORE_POOL + SECTOR_POOL if c not in quotes],
        "baseline_missing": [c for c, _ in CORE_POOL if not (baseline.get(c) or {}).get(label)],
    }
    # 2026-12-03: 新浪 ETF 超大单排行（真实主力净额，排行覆盖）作为价量代理的交叉验证。
    sina_flow = fetch_sina_main_flow()
    if sina_flow:
        sina_flow["date"] = today
        result["sina_flow"] = sina_flow

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=1))

    # 状态机
    state = load_state(today) if not args.dry_run else {
        "date": today, "raw": None, "streak": 0, "confirmed": "NORMAL",
        "last_pushed": None, "last_pushed_at": None, "push_count": 0,
        "data_fail_streak": 0, "data_alerted": False, "last_sina_flow": None,
    }
    if sina_flow:
        prev = state.get("last_sina_flow") or {}
        if prev.get("date") == today and prev.get("items"):
            common = [c for c in sina_flow["items"] if c in prev["items"]]
            if common:
                sina_flow["delta_yi"] = round(sum(
                    sina_flow["items"][c]["r0_net_yi"]
                    - prev["items"][c]["r0_net_yi"] for c in common), 2)
                sina_flow["delta_coverage"] = len(common)
        state["last_sina_flow"] = sina_flow
    previous_confirmed = state.get("confirmed", "NORMAL")
    data_insufficient = (verdict_raw == "DATA_INSUFFICIENT")
    run_status = "ok"

    if data_insufficient:
        run_status = "data_insufficient"
        state["data_fail_streak"] = int(state.get("data_fail_streak", 0)) + 1
        confirmed = previous_confirmed
        msg = None
        if (state["data_fail_streak"] >= DATA_FAIL_ALERT
                and not state.get("data_alerted") and not args.dry_run and not args.no_push):
            msg = ("⚠️ <b>国家队盘中代理：数据不足</b>\n"
                   f"连续 {state['data_fail_streak']} 次抓取/基线不完整，已暂停信号判断。\n"
                   f"缺失基线: {', '.join(result['baseline_missing'][:6]) or '—'}")
            if push_telegram(msg):
                state["data_alerted"] = True
    elif verdict_raw == state.get("raw"):
        state["streak"] = int(state.get("streak", 0)) + 1
        if state["streak"] >= CONFIRM_STREAK:
            state["confirmed"] = verdict_raw
        confirmed = state["confirmed"]
        state["data_fail_streak"] = 0
    else:
        state["raw"] = verdict_raw
        state["streak"] = 1
        if state["streak"] >= CONFIRM_STREAK:
            state["confirmed"] = verdict_raw
        confirmed = state["confirmed"]
        state["data_fail_streak"] = 0

    # 2026-12-03: 盘中每半小时一条（8 个有效时点），不再只在状态变化时推。
    # 方向变化时消息加 🚨 前缀；正常日也照常播报方向/广度/价量指标。
    changed = (confirmed != state.get("last_pushed")
               and state.get("last_pushed") is not None)
    should_push = (
        not data_insufficient
        and int(state.get("push_count", 0)) < MAX_PUSH_PER_DAY
    )
    msg = build_summary(result, confirmed, changed=changed) if should_push else None

    if args.print_msg and msg:
        print("\n" + "═" * 20 + " 推送预览 " + "═" * 20)
        print(msg)
        print("═" * 56 + "\n")

    logger.info("代理 %s | 原始=%s 确认=%s streak=%d | 广度=%d/8 中位倍数=%s 中位溢价=%s",
                label, verdict_raw, confirmed, state["streak"], metrics["breadth"],
                metrics.get("median_ratio"), metrics.get("median_premium"))

    if args.dry_run:
        print(json.dumps({**result, "confirmed": confirmed,
                          "streak": state["streak"], "should_push": should_push,
                          "message": msg}, ensure_ascii=False, indent=1))
        return 0

    # 落盘：快照 + 状态
    append_snapshot({**result, "confirmed": confirmed,
                     "streak": state["streak"], "should_push": should_push})
    state["last_run"] = now.isoformat(timespec="seconds")
    state["last_label"] = label
    state["last_status"] = run_status
    state["last_verdict_raw"] = verdict_raw
    state["last_metrics"] = metrics

    if should_push and msg and not args.no_push:
        if push_telegram(msg):
            state["last_pushed"] = confirmed
            state["last_pushed_at"] = now.isoformat(timespec="seconds")
            state["push_count"] = int(state.get("push_count", 0)) + 1
            logger.info("📢 已推送: %s", confirmed)
        else:
            logger.error("❌ 推送失败，下轮重试")
    save_state(state)
    return 0


if __name__ == "__main__":
    sys.exit(main())
