# -*- coding: utf-8 -*-
"""出场纪律参数 — 单一真源加载器

09:20 盘前纪律卡（trading-journal/preopen_discipline.py）与本目录的 V6 展示层
（decision_card / risk_guard_view / risk_state）必须读同一份 JSON，禁止各自硬编码。
真源: ~/projects/trading-journal/config/exit_rules.json
测试可用环境变量 EXIT_RULES_FILE 覆盖。

Changelog
─────────
2026-11-27 Claude: 新建。用户裁定统一口径：
  - 移动止盈激活 = 持仓峰值浮盈「曾达」+10%（不是当前浮盈，冲高回落不解除）
  - 回撤基准 = 持仓期最高收盘价；回撤 8% → 清仓剩余仓位
  - 止损 = 成本 -8% 减半 / -13% 清仓
告警: 文件缺失/非法时回退内置默认并向 stderr 告警；健康检查
  (v6_exit_rules_single_source) 会校验真源文件与各调用点。
"""
from __future__ import annotations

import json
import os
import sys

RULES_PATH = os.path.expanduser(os.environ.get(
    "EXIT_RULES_FILE",
    "~/projects/trading-journal/config/exit_rules.json"))

DEFAULTS = {
    "stop_warn_pct": 0.08,
    "stop_hard_pct": 0.13,
    "trail_activate_pct": 0.10,
    "trail_dd_pct": 0.08,
}


def load(path: str | None = None) -> tuple[dict, str]:
    """返回 (参数, 异常说明)。异常说明非空 = 已回退内置默认。"""
    path = path or RULES_PATH
    try:
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
        rules = {k: float(raw[k]) for k in DEFAULTS}
    except Exception as exc:
        print(f"[warn] 出场纪律参数不可用 {path} ({exc.__class__.__name__}: {exc})，"
              f"回退内置默认", file=sys.stderr)
        return dict(DEFAULTS), str(exc)
    for k, v in rules.items():
        if not 0 < v < 1:
            print(f"[warn] 出场纪律参数越界 {k}={v}，回退内置默认", file=sys.stderr)
            return dict(DEFAULTS), f"{k} out of range"
    return rules, ""


RULES, RULES_ERROR = load()

STOP_WARN_PCT = RULES["stop_warn_pct"]
STOP_HARD_PCT = RULES["stop_hard_pct"]
TRAIL_ACTIVATE_PCT = RULES["trail_activate_pct"]
TRAIL_DD_PCT = RULES["trail_dd_pct"]


def exit_rule_text() -> str:
    """一行版出场纪律（供报告/看板复用，避免各处再拼数字）。"""
    return (f"浮盈曾达+{TRAIL_ACTIVATE_PCT:.0%}后自峰值收盘回撤"
            f"{TRAIL_DD_PCT:.0%}清仓剩余 · 浮亏-{STOP_WARN_PCT:.0%}减半/"
            f"-{STOP_HARD_PCT:.0%}清仓")
