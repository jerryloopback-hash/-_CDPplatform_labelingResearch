"""
阶段2b · 统计 / RFM 标签 (rfm_labels.py) —— 对应 7.1.2
========================================================
职责：在两个数据集上跑 RFM，重点对比「分位数分箱 vs 固定阈值分箱」，
      验证阶段1 发现的"低频长尾数据下分位数分箱会失效"。

两版 RFM：
  版本A · Yelp（代理 M）：R=recency_days, F=city_review_count, M=useful_received
          —— 演示低频数据（F 中位数=1）下 qcut 切不出均匀档
  版本B · UCI Online Retail（真实 M）：从原始交易重算 R/F/M
          —— 有真实金额，分位数分箱正常，作为对照

每版都做两条分箱路线：
  · 分位数分箱 qcut：各档人数尽量均衡，自适应分布
  · 固定阈值分箱：业务定义绝对边界，跨期可比

打分方向：R 反向（越近越高分），F/M 正向。RFM 三分数拼成分层。

用法：
    python rfm_labels.py
产出：
    out/rfm_yelp.csv, out/rfm_uci.csv
    out/rfm_summary.md
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

LAB_DIR = Path(__file__).resolve().parent
PREP_DIR = LAB_DIR.parent / "1_prep"
UCI_DIR = LAB_DIR.parent / "0_data" / "raw" / "uci"
OUT_DIR = LAB_DIR / "out"
OUT_DIR.mkdir(exist_ok=True)


# ==== 分箱工具 ============================================================
def score_quantile(s: pd.Series, reverse: bool = False, q: int = 5) -> pd.Series:
    """
    分位数打分 1..q。reverse=True 用于 R（值越小分越高）。
    注意：用 rank(method='first') 是为了让 qcut 不报错，但这会把**同值用户按行序
    任意劈到不同档**——这正是低频数据下分位数分箱的失效点，由 diagnose_qcut 揭示。
    """
    ranks = pd.qcut(s.rank(method="first"), q, labels=False, duplicates="drop") + 1
    ranks = ranks.astype(int)
    qn = ranks.max()
    return (qn + 1 - ranks) if reverse else ranks


def diagnose_qcut(s: pd.Series, score: pd.Series) -> dict:
    """
    如实诊断分位数分箱质量：
      - 出现最多的那个值（众数），它的用户是否被劈到多个分数档？
      - 劈开比例越高，说明分位数分箱在该维越不合理。
    """
    mode_val = s.mode().iloc[0]
    mask = s == mode_val
    n_bins_for_mode = int(score[mask].nunique())
    return {
        "mode_value": float(mode_val),
        "mode_share": float(mask.mean()),
        "mode_split_into_bins": n_bins_for_mode,  # >1 即为"同值被任意劈开"
    }


def score_fixed(s: pd.Series, edges: list[float], reverse: bool = False) -> pd.Series:
    """固定阈值打分：edges 是升序边界，落入第 i 段得 i+1 分。"""
    labels = list(range(1, len(edges)))
    sc = pd.cut(s, bins=edges, labels=labels, include_lowest=True).astype(float)
    sc = sc.fillna(1).astype(int)
    return (len(edges) - sc) if reverse else sc


def tier_from_rfm(r, f, m) -> str:
    """把 R/F/M 三个分数收敛成命名分层（简化版 11 分群思路）。"""
    total = r + f + m
    if r >= 4 and f >= 4 and m >= 4:
        return "冠军客户"
    if f >= 4 and m >= 4:
        return "忠诚高价值"
    if r >= 4 and f <= 2:
        return "新客/近期首单"
    if r <= 2 and f >= 3 and m >= 3:
        return "流失预警(曾高价值)"
    if r <= 2:
        return "沉睡/流失"
    if total >= 9:
        return "潜力客户"
    return "一般客户"


# ==== 版本A：Yelp 代理 M ==================================================
def rfm_yelp() -> tuple[pd.DataFrame, dict]:
    csv = next(PREP_DIR.glob("user_table_*.csv"), None)
    df = pd.read_csv(csv)
    meta = json.loads((PREP_DIR / "_snapshot_meta.json").read_text(encoding="utf-8"))

    r, f = df["recency_days"], df["city_review_count"]
    m = df["useful_received"]  # 代理货币：评论获得的有用票

    diag = {"F_median": float(f.median()), "F_p25": float(f.quantile(.25)),
            "F_p75": float(f.quantile(.75)), "F_max": int(f.max())}

    # 分位数分箱
    df["R_q"] = score_quantile(r, reverse=True)
    df["F_q"] = score_quantile(f, reverse=False)
    df["M_q"] = score_quantile(m, reverse=False)
    # 如实诊断：F 的众数用户是否被劈到多个档（低频失效的真相）
    diag["F_qcut"] = diagnose_qcut(f, df["F_q"])

    # 固定阈值分箱（按业务/年设计，呼应文旅低频）
    df["R_f"] = score_fixed(r, [-1, 365, 1095, 2190, 1e9], reverse=True)  # 越近越高
    df["F_f"] = score_fixed(f, [0, 1, 2, 5, 1e9])   # 1 / 2 / 3-5 / 5+
    df["M_f"] = score_fixed(m, [-1, 0, 2, 10, 1e9])

    df["tier_quantile"] = [tier_from_rfm(a, b, c) for a, b, c in
                           zip(df["R_q"], df["F_q"], df["M_q"])]
    df["tier_fixed"] = [tier_from_rfm(a, b, c) for a, b, c in
                        zip(df["R_f"], df["F_f"], df["M_f"])]

    df[["user_id", "R_q", "F_q", "M_q", "R_f", "F_f", "M_f",
        "tier_quantile", "tier_fixed"]].to_csv(
        OUT_DIR / "rfm_yelp.csv", index=False, encoding="utf-8-sig")
    return df, {**meta, **diag}


# ==== 版本B：UCI 真实金额 =================================================
def rfm_uci() -> tuple[pd.DataFrame, dict]:
    xlsx = next(UCI_DIR.glob("*.xlsx"), None)
    if xlsx is None:
        return pd.DataFrame(), {}
    raw = pd.read_excel(xlsx)

    # 清洗（呼应阶段0诊断：24.9% 缺 CustomerID、'C'开头退单）
    n0 = len(raw)
    raw = raw.dropna(subset=["CustomerID"])
    raw = raw[~raw["InvoiceNo"].astype(str).str.startswith("C")]  # 去退单
    raw = raw[(raw["Quantity"] > 0) & (raw["UnitPrice"] > 0)]
    raw["amount"] = raw["Quantity"] * raw["UnitPrice"]
    raw["InvoiceDate"] = pd.to_datetime(raw["InvoiceDate"])
    clean = {"raw_rows": n0, "clean_rows": len(raw),
             "dropped_pct": (n0 - len(raw)) / n0}

    snapshot = raw["InvoiceDate"].max() + pd.Timedelta(days=1)
    g = raw.groupby("CustomerID")
    cust = pd.DataFrame({
        "recency_days": (snapshot - g["InvoiceDate"].max()).dt.days,
        "frequency": g["InvoiceNo"].nunique(),
        "monetary": g["amount"].sum(),
    }).reset_index()

    diag = {"snapshot": str(snapshot.date()), "n_customers": len(cust),
            "F_median": float(cust["frequency"].median()),
            "M_median": float(cust["monetary"].median()), **clean}

    r, f, m = cust["recency_days"], cust["frequency"], cust["monetary"]
    cust["R_q"] = score_quantile(r, reverse=True)
    cust["F_q"] = score_quantile(f, reverse=False)
    cust["M_q"] = score_quantile(m, reverse=False)
    diag["F_qcut"] = diagnose_qcut(f, cust["F_q"])

    cust["R_f"] = score_fixed(r, [-1, 30, 90, 180, 1e9], reverse=True)
    cust["F_f"] = score_fixed(f, [0, 1, 3, 8, 1e9])
    cust["M_f"] = score_fixed(m, [-1, 100, 500, 2000, 1e9])

    cust["tier_quantile"] = [tier_from_rfm(a, b, c) for a, b, c in
                             zip(cust["R_q"], cust["F_q"], cust["M_q"])]
    cust["tier_fixed"] = [tier_from_rfm(a, b, c) for a, b, c in
                          zip(cust["R_f"], cust["F_f"], cust["M_f"])]
    cust.to_csv(OUT_DIR / "rfm_uci.csv", index=False, encoding="utf-8-sig")
    return cust, diag


def summarize(yelp, ydiag, uci, udiag) -> str:
    L = ["# 阶段2b · RFM 标签结果小结\n",
         "## 核心对比：分位数分箱 vs 固定阈值分箱\n"]

    yq = ydiag["F_qcut"]
    L.append("### 版本A · Yelp（代理 M = useful_received）")
    L.append(f"- F(city_review_count) 分布：中位数={ydiag['F_median']:.0f}, "
             f"p25={ydiag['F_p25']:.0f}, p75={ydiag['F_p75']:.0f}, max={ydiag['F_max']}")
    L.append(f"- **分位数分箱失效实证**：出现最多的 F 值是 {yq['mode_value']:.0f}"
             f"（占 {yq['mode_share']:.1%} 的用户），这批**完全相同**的用户却被 qcut "
             f"按行序任意劈到了 **{yq['mode_split_into_bins']} 个不同分数档**。"
             f"即两个都只评论1次的游客，可能一个得高分一个得低分——分档失去业务意义。")
    L.append(f"- 固定阈值分箱按「1/2/3-5/5+」切，同值用户必得同分，边界稳定、业务可解释，更适合此场景。\n")
    L.append("#### Yelp 分层分布（固定阈值版）\n| 分层 | 用户数 | 占比 |\n|---|---|---|")
    n = len(yelp)
    for k, v in yelp["tier_fixed"].value_counts().items():
        L.append(f"| {k} | {v:,} | {v/n:.1%} |")

    if len(uci):
        L.append("\n### 版本B · UCI Online Retail（真实金额 M）")
        L.append(f"- 清洗：{udiag['raw_rows']:,} → {udiag['clean_rows']:,} 行 "
                 f"(剔除缺CustomerID/退单/非正数量，共去 {udiag['dropped_pct']:.1%})")
        L.append(f"- 客户数 {udiag['n_customers']:,} | 快照 {udiag['snapshot']} | "
                 f"F中位数={udiag['F_median']:.0f} | M中位数={udiag['M_median']:.0f}")
        uq = udiag["F_qcut"]
        L.append(f"- 分位数分箱诊断：最多的 F 值={uq['mode_value']:.0f}"
                 f"（占 {uq['mode_share']:.1%}），被劈到 {uq['mode_split_into_bins']} 档。"
                 f"分布比 Yelp 连续、众数占比低，分位数分箱的劈裂问题轻得多，与 Yelp 形成对照。\n")
        L.append("#### UCI 分层分布（分位数版）\n| 分层 | 客户数 | 占比 |\n|---|---|---|")
        m = len(uci)
        for k, v in uci["tier_quantile"].value_counts().items():
            L.append(f"| {k} | {v:,} | {v/m:.1%} |")

    L.append("\n## 结论")
    L.append("1. **分箱方法要看数据分布**：低频长尾（Yelp游客）用固定阈值更稳；"
             "交易连续（UCI零售）分位数分箱可行。")
    L.append("2. **代理 M 可用但需谨慎**：Yelp 无金额，useful_received 反映影响力而非消费，"
             "解读时要说明口径（呼应7.2.2 商业消费数据残缺用代理）。")
    L.append("3. RFM 分数可直接作为下游**聚类/监督学习的输入特征**（承上启下）。")
    return "\n".join(L)


def main() -> None:
    print("== 版本A: Yelp RFM ==")
    yelp, ydiag = rfm_yelp()
    yq = ydiag["F_qcut"]
    print(f"  F众数={yq['mode_value']:.0f}(占{yq['mode_share']:.1%}) 被劈到 "
          f"{yq['mode_split_into_bins']} 档 → 分位数分箱失效")
    print("== 版本B: UCI RFM ==")
    uci, udiag = rfm_uci()
    if len(uci):
        uq = udiag["F_qcut"]
        print(f"  清洗 {udiag['raw_rows']:,}→{udiag['clean_rows']:,} | "
              f"F众数被劈到 {uq['mode_split_into_bins']} 档")

    md = summarize(yelp, ydiag, uci, udiag)
    (OUT_DIR / "rfm_summary.md").write_text(md, encoding="utf-8")
    print("\n" + md)


if __name__ == "__main__":
    main()
