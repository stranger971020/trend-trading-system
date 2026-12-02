#!/usr/bin/env python3
"""
intraday_monitor_bot.py — 盘中监控 bot（盘中预案实时触发）

把晚报里的"明日盘中预案"从被动表格变成开盘那一刻主动响起的闹钟。
A股交易时段实时监控弱势指数(深成399001/创业板399006)：
  · 开盘预案 (9:31 一次性): min(深成,创业板) 低开 ≤ -2.5% → 降仓
  · 盘中预案 (30s 轮询):   min(深成,创业板) 当日低点 ≤ -4.0% → 止损
预案全部数据驱动: 阈值/动作/历史表现读 backtest/intraday_gap_rules.json 的 threshold 字段。

数据源 (实测 2026-08-19, 记忆 [[a-share-intraday-data-sources]]):
  主源 腾讯 qt.gtimg.cn  85-96ms 无 Referer 单请求批量
  备源 新浪 hq.sinajs.cn 需 Referer
  东财/Tushare 盘中 明确排除(被墙/无权限)

防静默失败:
  · 每日日志 + 状态文件 (健康检查 freshness 兜底: 9:20 没启动 → 14:00 那次检查发现)
  · 冻结检测: 行情时间戳连续3次不推进 → 切备源 + 推TG
  · 双源全挂5次 → 降级为仅保留开盘判定 + 推TG"源异常"
  · 收盘总结(无论是否触发) = 每日心跳, 收不到即知 bot 没跑

用法:
  python3 intraday_monitor_bot.py                   # 正常模式 (launchd 09:20)
  python3 intraday_monitor_bot.py --validate        # 验证模式 (首日: 详细日志)
  python3 intraday_monitor_bot.py --simulate --no-telegram   # 离线模拟(用盘后数据测触发逻辑)

── Changelog ──
# 2026-12-02 Claude: 日志降噪 — 逐轮 poll 日志改为每 10 轮（约 5 分钟）或 fired 变化时写；
#   launchd 去掉 --validate（该 flag 只加"模式: validate"与逐轮日志，不影响触发/推送）。
# 2026-08-19 Claude: 初版 — 盘中监控 bot (复盘线程: 晚报预案→盘中闹钟)
#               数据源实测支撑: 腾讯主+新浪备, 东财/Tushare 排除 (见 memory/a-share-intraday-data-sources)
#               设计: 9:31开盘一次性判定 + 30s轮询; 状态机去重; 冻结检测/交叉验证/双源降级
#               收盘总结=每日心跳; --validate 首日验证 (内嵌原A测试)
# ─────────────
"""
import argparse
import json
import os
import sys
import time
import urllib.request
from datetime import datetime, timedelta

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, PROJECT_ROOT)

RULES_JSON = os.path.join(SCRIPT_DIR, "intraday_gap_rules.json")
LOGS_DIR = os.path.join(PROJECT_ROOT, "logs")
STATE_PATH = os.path.join(PROJECT_ROOT, "data_storage", "intraday_monitor_state.json")

# 指数映射: tushare_code -> (gtimg, sina)
IDX_MAP = {
    "000001.SH": {"gtimg": "sh000001", "sina": "sh000001", "name": "上证指数"},
    "399001.SZ": {"gtimg": "sz399001", "sina": "sz399001", "name": "深证成指"},
    "399006.SZ": {"gtimg": "sz399006", "sina": "sz399006", "name": "创业板指"},
}
ALL_GTIMG = ",".join(v["gtimg"] for v in IDX_MAP.values())
ALL_SINA = ",".join(v["sina"] for v in IDX_MAP.values())

POLL_INTERVAL = 30          # 秒 (用户确认)
OPEN_CHECK_AT = (9, 31)     # 开盘判定时刻 (连续竞价第一分钟, 避开集合竞价未稳)
CLOSE_AT = (15, 0)
CROSS_EVERY = 10            # 每 N 次轮询交叉验证备源
POLL_LOG_EVERY = 10         # 每 N 次轮询写一行详细日志（约 5 分钟）；fired 变化时必写
FREEZE_LIMIT = 3            # 时间戳连续不推进 N 次 → 判冻结
FAIL_LIMIT = 5              # 双源连续失败 N 次 → 降级
STALE_SWITCH_ALERTED_KEY = "_source_switched"
TIMEOUT = 6.0
UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36"


def _now():
    return datetime.now()


def _hhmm(now):
    return now.hour * 60 + now.minute


def _in_trading_session(now):
    """A股交易时段(冻结检测/轮询判定生效窗口): 9:31-11:30 或 13:00-15:00。

    午休(11:30-13:00)行情时间戳天然冻结, 若不做窗口守卫会误报"主源冻结"。
    """
    m = _hhmm(now)
    return (9 * 60 + 31) <= m < (11 * 60 + 30) or (13 * 60) <= m < (15 * 60)


def is_trading_day(now=None):
    """Tushare trade_cal 精确判定交易日 (含节假日); 失败退化周末判定。"""
    now = now or _now()
    today = now.strftime("%Y%m%d")
    # 周末快速短路
    if now.weekday() >= 5:
        return False
    try:
        import tushare as ts
        from config import TUSHARE_TOKEN
        pro = ts.pro_api(TUSHARE_TOKEN)
        df = pro.trade_cal(exchange="SSE", start_date=today, end_date=today)
        if df is not None and not df.empty:
            return bool(df.iloc[0]["is_open"] == 1)
    except Exception as e:
        print(f"⚠️ trade_cal 查询失败, 退化周末判定: {e}", file=sys.stderr)
    return True


# ────────────────────────────────────────────────────────────
# 行情拉取 (腾讯主 / 新浪备)
# ────────────────────────────────────────────────────────────

def _fetch(url, headers=None):
    req = urllib.request.Request(url, headers=headers or {"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
        return r.read().decode("gbk", errors="replace")


def fetch_tencent(codes):
    """腾讯 gtimg → {ts_code: quote}. 字段: 1名称 2代码 3现价 4昨收 5今开 30时间 33最高 34最低."""
    txt = _fetch(f"https://qt.gtimg.cn/q={codes}")
    out = {}
    for line in txt.split(";"):
        if '="' not in line:
            continue
        gcode = line.split("=")[0].strip().replace("v_", "")
        f = line.split('"')[1].split("~")
        if len(f) < 35:
            continue
        for code, v in IDX_MAP.items():
            if v["gtimg"] == gcode:
                out[code] = {
                    "name": f[1], "cur": float(f[3]), "prev_close": float(f[4]),
                    "open": float(f[5]), "high": float(f[33]), "low": float(f[34]),
                    "time": _parse_ts(f[30]),
                }
                break
    if not out:
        raise RuntimeError("gtimg 解析为空")
    return out


def fetch_sina(codes):
    """新浪 sinajs → {ts_code: quote} (需 Referer). 指数格式: 0名称 1今开 2昨收 3现价 4最高 5最低 30日期 31时间."""
    hdr = {"User-Agent": UA, "Referer": "https://finance.sina.com.cn"}
    txt = _fetch(f"https://hq.sinajs.cn/list={codes}", hdr)
    out = {}
    for line in txt.split(";"):
        if "hq_str_" not in line:
            continue
        scode = line.split("hq_str_")[1].split("=")[0].strip()
        inner = line.split('"')[1]
        if not inner or inner.startswith("00"):
            continue
        f = inner.split(",")
        if len(f) < 6:
            continue
        for code, v in IDX_MAP.items():
            if v["sina"] == scode:
                out[code] = {
                    "name": f[0], "open": float(f[1]), "prev_close": float(f[2]),
                    "cur": float(f[3]), "high": float(f[4]), "low": float(f[5]),
                    "time": _parse_sina_ts(f[30] if len(f) > 30 else "", f[31] if len(f) > 31 else ""),
                }
                break
    if not out:
        raise RuntimeError("sinajs 解析为空")
    return out


def _parse_ts(s):
    """gtimg 时间 'YYYYMMDDHHMMSS' → datetime (解析失败 None)."""
    s = s.strip()
    if len(s) >= 14 and s[:8].isdigit():
        try:
            return datetime.strptime(s[:14], "%Y%m%d%H%M%S")
        except ValueError:
            pass
    return None


def _parse_sina_ts(dstr, tstr):
    """新浪 日期'2026-08-19' + 时间'15:00:00' → datetime."""
    try:
        return datetime.strptime(f"{dstr.strip()} {tstr.strip()}", "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return None


def load_rules():
    """读 intraday_gap_rules.json → preplans (仅含 threshold 的). 缺失→退出."""
    if not os.path.exists(RULES_JSON):
        print(f"❌ 缺少 {RULES_JSON}", file=sys.stderr)
        sys.exit(2)
    with open(RULES_JSON, encoding="utf-8") as f:
        data = json.load(f)
    preplans = [p for p in data.get("preplans", []) if p.get("threshold")]
    return data.get("meta", {}), preplans


# ────────────────────────────────────────────────────────────
# 监控器
# ────────────────────────────────────────────────────────────

class Monitor:
    def __init__(self, meta, preplans, validate=False, no_telegram=False, simulate=False):
        self.meta = meta
        self.preplans = preplans
        self.validate = validate
        self.no_telegram = no_telegram
        self.simulate = simulate
        self.fired = {p["key"]: False for p in preplans}
        self.quotes = {}
        self.source = "tencent"
        self.last_ts = None
        self.stale_count = 0
        self.fail_count = 0
        self.poll_count = 0
        self._last_fired_txt = None
        self.degraded = False
        self.source_alerted = False
        self.log_path = os.path.join(LOGS_DIR, f"intraday_monitor_{_now().strftime('%Y%m%d')}.log")

    # ── 日志 ──
    def log(self, msg, stderr=False):
        line = f"[{_now().strftime('%H:%M:%S')}] {msg}"
        print(line, file=sys.stderr if stderr else sys.stdout, flush=True)
        try:
            os.makedirs(LOGS_DIR, exist_ok=True)
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError:
            pass

    # ── 发送 ──
    def send(self, text):
        self.log(f"TG: {text.replace(chr(10), ' ⏎ ')[:120]}")
        if self.no_telegram:
            print(f"─── [TEST no-telegram] 将推送 ───\n{text}\n──────────────────────────", flush=True)
            return True
        try:
            from notify.telegram_sender import send_single_message
            return bool(send_single_message(text, parse_mode=""))
        except Exception as e:
            self.log(f"❌ Telegram 发送失败: {e}", stderr=True)
            return False

    # ── 行情拉取(主源失败切备源) ──
    def fetch(self):
        for src, fn, codes in [("tencent", fetch_tencent, ALL_GTIMG), ("sina", fetch_sina, ALL_SINA)]:
            try:
                q = fn(codes)
                if q:
                    self.source = src
                    self.fail_count = 0
                    self.degraded = False
                    return q
            except Exception as e:
                self.log(f"⚠️ {src} 拉取失败: {e}", stderr=True)
        self.fail_count += 1
        self.log(f"⚠️ 双源连续失败 #{self.fail_count}/{FAIL_LIMIT}", stderr=True)
        if self.fail_count >= FAIL_LIMIT and not self.source_alerted:
            self.send("⚠️ 盘中监控 · 数据源全部异常，预案无法继续监控！\n"
                      "已保留开盘预案已判定结果。请检查网络/代理。")
            self.source_alerted = True
            self.degraded = True
        return None

    # ── 冻结检测: 行情时间戳连续不推进 → 切换主/备 ──
    def _check_freeze(self):
        if not self.quotes:
            return
        ts = self.quotes.get("399001.SZ", {}).get("time") or self.quotes.get("399006.SZ", {}).get("time")
        if ts is None:
            return
        if ts == self.last_ts:
            self.stale_count += 1
        else:
            self.stale_count = 0
        self.last_ts = ts
        if self.stale_count >= FREEZE_LIMIT and not self.source_alerted and _in_trading_session(_now()) and not self.simulate:
            other = "sina" if self.source == "tencent" else "tencent"
            self.log(f"⚠️ {self.source} 行情冻结(时间戳 {ts} 连续{FREEZE_LIMIT}次不推进) → 切{other}", stderr=True)
            self.send(f"⚠️ 盘中监控 · 主源({self.source})行情冻结，已切换{other}。")
            self.source_alerted = True

    # ── 交叉验证: 每 CROSS_EVERY 次拉备源对比现价 ──
    def _cross_check(self):
        if self.source == "tencent":
            try:
                q2 = fetch_sina(ALL_SINA)
            except Exception:
                return
        else:
            try:
                q2 = fetch_tencent(ALL_GTIMG)
            except Exception:
                return
        for code in IDX_MAP:
            if code in self.quotes and code in q2:
                a, b = self.quotes[code]["cur"], q2[code]["cur"]
                if a and b and abs(a - b) / max(1e-9, b) > 0.005:
                    self.log(f"⚠️ 交叉验证差异>0.5%: {code} 主{a:.2f} vs 备{b:.2f}", stderr=True)

    # ── 单个预案评估: 返回 (code, value) 或 None ──
    def _evaluate(self, pp):
        t = pp["threshold"]
        vals = []
        for code in t["targets"]:
            q = self.quotes.get(code)
            if not q or not q.get("prev_close"):
                continue
            pc = q["prev_close"]
            if t["basis"] == "gap":
                v = (q["open"] / pc - 1) * 100
            elif t["basis"] == "low":
                v = (q["low"] / pc - 1) * 100
            else:
                continue
            vals.append((code, v))
        if not vals:
            return None
        code, v = min(vals, key=lambda x: x[1])  # 取最弱指数 (=min)
        if t["op"] == "le" and v <= t["value"]:
            return code, v
        return None

    # ── 预案告警 ──
    def _alert(self, pp, code, v):
        q = self.quotes.get(code, {})
        basis_txt = "低开" if pp["threshold"]["basis"] == "gap" else "盘中低点"
        idx_name = q.get("name", code)
        msg = (f"⚠️ 盘中预案触发 · {pp['name']}\n"
               f"   当前: {idx_name} {basis_txt} {v:.2f}%\n"
               f"   动作: {pp.get('action', '')} · 历史命中 {pp.get('hit_rate', 0)*100:.0f}% / 误报 {pp.get('fp_rate', 0)*100:.0f}%\n"
               f"   回测: lift {pp.get('lift', '-')} · 触发 {pp.get('triggers', '-')} 次")
        self.send(msg)

    # ── 开盘一次性判定 ──
    def open_check(self):
        for pp in self.preplans:
            if pp["threshold"].get("window") == "open" and not self.fired[pp["key"]]:
                r = self._evaluate(pp)
                if r:
                    code, v = r
                    self.fired[pp["key"]] = True
                    self.log(f"⚡ 开盘预案触发 {pp['key']}: {code} {v:.2f}%")
                    self._alert(pp, code, v)

    # ── 盘中轮询判定 ──
    def intraday_check(self):
        for pp in self.preplans:
            if pp["threshold"].get("window") == "intraday" and not self.fired[pp["key"]]:
                r = self._evaluate(pp)
                if r:
                    code, v = r
                    self.fired[pp["key"]] = True
                    self.log(f"⚡ 盘中预案触发 {pp['key']}: {code} {v:.2f}%")
                    self._alert(pp, code, v)

    # ── 每轮轮询 ──
    def poll(self, poll_line=None):
        self.poll_count += 1
        q = self.fetch()
        if not q:
            return
        self.quotes = q
        self._check_freeze()
        if self.poll_count % CROSS_EVERY == 0:
            self._cross_check()
        if not self.degraded:
            self.intraday_check()
        # 轮询日志行
        parts = []
        for code, v in IDX_MAP.items():
            qq = q.get(code)
            if qq:
                gap = (qq["open"] / qq["prev_close"] - 1) * 100 if qq["prev_close"] else 0.0
                low = (qq["low"] / qq["prev_close"] - 1) * 100 if qq["prev_close"] else 0.0
                parts.append(f"{v['name']} 开{qq['open']:.2f}/低{qq['low']:.2f}/现{qq['cur']:.2f} gap={gap:+.2f}% low={low:+.2f}%")
        fired_txt = "+".join(k for k, f in self.fired.items() if f) or "-"
        # 2026-12-02: 逐轮日志降噪 — 正常情况下每 10 轮（约 5 分钟）记一行；
        # 预案触发状态变化时立即记；--validate 仍保留逐轮详细日志供人工排查。
        _fired_changed = (fired_txt != self._last_fired_txt)
        if self.validate or _fired_changed or self.poll_count % POLL_LOG_EVERY == 0:
            self.log(f"poll#{self.poll_count} src={self.source} {' | '.join(parts)} | fired=[{fired_txt}]"
                     + (f" {poll_line}" if poll_line else ""))
        self._last_fired_txt = fired_txt

    # ── 收盘总结 (每日心跳) ──
    def close_summary(self):
        fired_keys = [k for k, f in self.fired.items() if f]
        lines = [f"📊 盘中监控收工 {_now().strftime('%Y%m%d %H:%M')}"]
        if fired_keys:
            for k in fired_keys:
                pp = next((p for p in self.preplans if p["key"] == k), None)
                if pp:
                    lines.append(f"   ✅ {pp['name']} → {pp.get('action', '')}")
        else:
            lines.append("   今日无预案触发，监控全程正常 ✓")
        lines.append(f"   数据源: {self.source} · 轮询 {self.poll_count} 次")
        if self.validate:
            lines.append("   模式: validate")
        self.send("\n".join(lines))

    # ── 状态文件 ──
    def write_state(self):
        try:
            os.makedirs(os.path.dirname(STATE_PATH), exist_ok=True)
            state = {
                "date": _now().strftime("%Y%m%d"),
                "fired": [k for k, f in self.fired.items() if f],
                "source": self.source,
                "poll_count": self.poll_count,
                "degraded": self.degraded,
                "last_poll": _now().strftime("%H:%M:%S"),
                "validate": self.validate,
            }
            with open(STATE_PATH, "w", encoding="utf-8") as f:
                json.dump(state, f, ensure_ascii=False, indent=2)
        except OSError as e:
            self.log(f"⚠️ 状态文件写入失败: {e}", stderr=True)

    # ── 主循环 ──
    def run(self):
        self.log(f"🚀 盘中监控启动 · 预案 {len(self.preplans)} 条 · validate={self.validate} · poll={POLL_INTERVAL}s")
        if self.simulate:
            self._run_simulate()
            return
        if not is_trading_day():
            self.log("非交易日, 退出")
            return
        # 预热: 确认源可用 + 记 prev_close 基准 (9:20 启动)
        self.quotes = self.fetch()
        if not self.quotes:
            self.log("❌ 预热失败, 退出", stderr=True)
            return
        self.log("预热完成: 源可用, prev_close 基准已记")
        # 等到 9:31 开盘判定
        while _hhmm(_now()) < _hhmm(datetime(_now().year, _now().month, _now().day, *OPEN_CHECK_AT)):
            time.sleep(5)
        self.quotes = self.fetch()
        if self.quotes:
            self.open_check()
        # 盘中轮询至 15:00
        while _hhmm(_now()) < _hhmm(datetime(_now().year, _now().month, _now().day, *CLOSE_AT)):
            self.poll()
            time.sleep(POLL_INTERVAL)
        # 15:00 后
        self.close_summary()
        self.write_state()
        self.log("🏁 盘中监控结束")

    # ── 离线模拟 (用盘后数据测触发逻辑, 不 sleep) ──
    def _run_simulate(self):
        self.log("simulate: 用当前(盘后)行情模拟开盘判定 + 3 次轮询 + 收盘总结")
        self.quotes = self.fetch()
        if not self.quotes:
            self.log("❌ simulate 拉取失败", stderr=True)
            return
        self.open_check()
        for _ in range(3):
            self.poll()
        self.close_summary()
        self.write_state()


def main():
    parser = argparse.ArgumentParser(description="盘中监控 bot (盘中预案实时触发)")
    parser.add_argument("--validate", action="store_true", help="验证模式: 更详细日志, 首日用")
    parser.add_argument("--simulate", action="store_true", help="离线模拟: 用盘后行情跑完整流程(测触发逻辑)")
    parser.add_argument("--no-telegram", action="store_true", help="不真正推送 Telegram (测试用, 打印消息体)")
    args = parser.parse_args()
    if args.simulate and not args.no_telegram:
        print("--simulate 必须配 --no-telegram (避免用盘后数据误推真实告警)", file=sys.stderr)
        sys.exit(2)

    meta, preplans = load_rules()
    mon = Monitor(meta, preplans, validate=args.validate, no_telegram=args.no_telegram, simulate=args.simulate)
    mon.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
