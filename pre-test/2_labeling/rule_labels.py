"""
阶段2a · 人工规则标签 (rule_labels.py) —— 对应 7.1.1
=====================================================
职责：在用户宽表上，用「IF 条件 THEN 标签」的显式规则打标签，并演示规则冲突消解。

三类规则标签：
  1. 身份标签   —— 基于稳定属性（elite_years / fans），如"精英用户""社区KOC"
  2. 状态标签   —— 基于活跃状态（recency_days），如"活跃/沉睡/流失"
  3. 阈值标签   —— 基于行为阈值组合（评论数+广度），如"本地高频探店用户"

规则冲突消解（7.1.1 的要点）：
  一个用户可能同时命中多条"价值分层"规则，用**优先级消解(priority-based)**裁决——
  高优先级规则胜出，输出唯一的 value_tier。

设计原则：阈值全部集中在 RULES 区，显式、可审计、业务可改（呼应"规则=人写的树"）。
所有阈值均为**基于本数据分布的示例值**，迁移到真实数据需重新校准。

用法：
    python rule_labels.py
产出：
    2_labeling/out/rule_labels.csv        user_id + 各规则标签
    2_labeling/out/rule_labels_summary.md  标签分布与覆盖率
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

LAB_DIR = Path(__file__).resolve().parent
PREP_DIR = LAB_DIR.parent / "1_prep"
OUT_DIR = LAB_DIR / "out"
OUT_DIR.mkdir(exist_ok=True)


# ==== 规则阈值集中区（业务可改、可审计）==================================
RULES = {
    # 状态标签：按最近一次评论距快照的天数（Yelp 低频，阈值按"年"设，呼应7.2.3文旅）
    "active_days": 365,      # ≤1年 → 活跃
    "sleeping_days": 1095,   # 1~3年 → 沉睡；>3年 → 流失
    # 身份标签
    "elite_min_years": 1,    # elite_years≥1 → 精英用户
    "koc_min_fans": 50,      # fans≥50 → 社区KOC（意见领袖）
    # 阈值标签：本地高频探店
    "local_active_reviews": 5,   # 该城评论≥5
    "local_active_breadth": 5,   # 且逛过≥5家不同商户
    # 价值分层（会触发冲突，需优先级消解）
    "vip_useful": 50,        # 影响力高：useful_received≥50
    "vip_global_reviews": 100,   # 资深：全局评论≥100
}


def load_wide() -> tuple[pd.DataFrame, dict]:
    csv = next(PREP_DIR.glob("user_table_*.csv"), None)
    if csv is None:
        raise FileNotFoundError("未找到用户宽表，请先跑阶段1 build_user_table.py")
    df = pd.read_csv(csv, parse_dates=["last_review_date", "first_review_date",
                                       "yelping_since"])
    meta = json.loads((PREP_DIR / "_snapshot_meta.json").read_text(encoding="utf-8"))
    print(f"载入宽表: {csv.name} | {len(df):,} 用户 | 快照 {meta['snapshot_date']}")
    return df, meta


# ==== 1. 身份标签 =========================================================
def label_identity(df: pd.DataFrame) -> pd.DataFrame:
    df["is_elite"] = df["elite_years"].fillna(0) >= RULES["elite_min_years"]
    df["is_koc"] = df["fans"].fillna(0) >= RULES["koc_min_fans"]
    # 身份组合标签（供展示）
    df["identity_label"] = "普通用户"
    df.loc[df["is_koc"], "identity_label"] = "社区KOC"
    df.loc[df["is_elite"] & ~df["is_koc"], "identity_label"] = "精英用户"
    df.loc[df["is_elite"] & df["is_koc"], "identity_label"] = "精英KOC"
    return df


# ==== 2. 状态标签（生命周期）=============================================
def label_lifecycle(df: pd.DataFrame) -> pd.DataFrame:
    def _stage(days):
        if pd.isna(days):
            return "未知"
        if days <= RULES["active_days"]:
            return "活跃"
        if days <= RULES["sleeping_days"]:
            return "沉睡"
        return "流失"
    df["lifecycle"] = df["recency_days"].apply(_stage)
    return df


# ==== 3. 阈值标签 =========================================================
def label_threshold(df: pd.DataFrame) -> pd.DataFrame:
    # IF 该城评论≥5 AND 逛过≥5家商户 THEN 本地高频探店用户
    df["is_local_explorer"] = (
        (df["city_review_count"] >= RULES["local_active_reviews"]) &
        (df["n_business_reviewed"] >= RULES["local_active_breadth"])
    )
    return df


# ==== 4. 价值分层 + 规则冲突消解（优先级）=================================
def label_value_tier(df: pd.DataFrame) -> pd.DataFrame:
    """
    多条价值规则可能同时命中，用优先级消解（数字越小优先级越高）：
      P1 高影响力VIP : useful_received≥50
      P2 资深贡献者   : review_count_global≥100
      P3 本地活跃     : is_local_explorer
      P4 普通
    一个用户即使同时满足 P1/P2/P3，也只取优先级最高的 P1。
    """
    # 各规则命中布尔
    hit_vip = df["useful_received"].fillna(0) >= RULES["vip_useful"]
    hit_senior = df["review_count_global"].fillna(0) >= RULES["vip_global_reviews"]
    hit_local = df["is_local_explorer"]

    # 记录"命中了几条规则"以量化冲突
    df["_n_value_rules_hit"] = (hit_vip.astype(int) + hit_senior.astype(int)
                                + hit_local.astype(int))

    # 优先级消解：从低优先级到高优先级依次覆盖，最后留下的是最高优先级
    tier = pd.Series("普通用户", index=df.index)
    tier[hit_local] = "本地活跃用户"       # P3
    tier[hit_senior] = "资深贡献者"        # P2
    tier[hit_vip] = "高影响力VIP"          # P1（最后覆盖=最高优先级胜出）
    df["value_tier"] = tier
    return df


def summarize(df: pd.DataFrame, meta: dict) -> str:
    n = len(df)
    lines = ["# 阶段2a · 规则标签结果小结\n",
             f"- 数据：{meta['city']} | {n:,} 用户 | 快照 {meta['snapshot_date']}",
             f"- 方法：人工规则（7.1.1），阈值见 rule_labels.py 的 RULES 区\n"]

    def dist(col, title):
        vc = df[col].value_counts(dropna=False)
        cov = (df[col].notna() & (df[col] != "普通用户") & (df[col] != False)).mean()
        out = [f"\n## {title}（覆盖率 {cov:.1%}）\n", "| 标签值 | 用户数 | 占比 |", "|---|---|---|"]
        for k, v in vc.items():
            out.append(f"| {k} | {v:,} | {v/n:.1%} |")
        return "\n".join(out)

    lines.append(dist("identity_label", "身份标签"))
    lines.append(dist("lifecycle", "生命周期状态标签"))
    lines.append(dist("value_tier", "价值分层（优先级消解后）"))

    # 布尔标签覆盖率
    lines.append("\n## 布尔标签覆盖率\n")
    lines.append("| 标签 | True 用户数 | 覆盖率 |\n|---|---|---|")
    for col, name in [("is_elite", "精英用户"), ("is_koc", "社区KOC"),
                      ("is_local_explorer", "本地高频探店")]:
        c = int(df[col].sum())
        lines.append(f"| {name} | {c:,} | {c/n:.1%} |")

    # 冲突消解量化
    conflict = (df["_n_value_rules_hit"] >= 2).sum()
    lines.append(f"\n## 规则冲突消解\n")
    lines.append(f"- 同时命中≥2条价值规则的用户：**{conflict:,}** ({conflict/n:.1%})，"
                 f"均由优先级消解裁定为唯一 value_tier。")
    lines.append("- 冲突分布（命中规则数）：")
    for k, v in df["_n_value_rules_hit"].value_counts().sort_index().items():
        lines.append(f"  - 命中 {k} 条：{v:,} 人")
    return "\n".join(lines)


def main() -> None:
    df, meta = load_wide()
    df = label_identity(df)
    df = label_lifecycle(df)
    df = label_threshold(df)
    df = label_value_tier(df)

    keep = ["user_id", "identity_label", "is_elite", "is_koc",
            "lifecycle", "is_local_explorer", "value_tier", "_n_value_rules_hit"]
    df[keep].to_csv(OUT_DIR / "rule_labels.csv", index=False, encoding="utf-8-sig")

    md = summarize(df, meta)
    (OUT_DIR / "rule_labels_summary.md").write_text(md, encoding="utf-8")

    print("\n" + md)
    print(f"\n[保存] {OUT_DIR/'rule_labels.csv'}")


if __name__ == "__main__":
    main()
