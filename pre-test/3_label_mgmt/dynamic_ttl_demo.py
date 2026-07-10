"""
阶段3 · 动态标签 + TTL 演示 (dynamic_ttl_demo.py)
==================================================
职责：把"静态标签 / 动态标签 / 有效期(TTL)"从概念讲活。做一个可复现的"时间推进"实验：
      模拟当前日期从快照(2022-01-19)往后推进，观察三类标签各自如何反应。

演示三件事：
  1. 【TTL 过期】随时间推进，带 TTL 的标签逐批 expire_at 到期 → 标记为"已过期"。
  2. 【动态标签重算】以 lifecycle(生命周期) 为例：同一批用户，
     当前日期往后推 → recency 变大 → 活跃用户逐步滑向沉睡/流失。
     展示动态标签"不重算就说谎"。
  3. 【静态标签不动】identity_label 不随时间变，无需重算、无需过期。

为什么用"模拟时间推进"而不是等真实时间：
  Yelp 是历史数据，无法等真实时间流逝。我们把"假想的当前日期"往后拨，
  等价于观察 30/90/180/365 天后，若不重算，标签库会变成什么样。

用法：
    python dynamic_ttl_demo.py
产出：
    3_label_mgmt/dynamic_ttl_demo.md
    （直接读写 labels.db，需先跑 label_store.py 建库）
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pandas as pd

MGMT_DIR = Path(__file__).resolve().parent
PREP_DIR = MGMT_DIR.parent / "1_prep"
DB_PATH = MGMT_DIR / "labels.db"

# 生命周期规则阈值（须与阶段2a rule_labels.py 一致）
ACTIVE_DAYS = 365
SLEEPING_DAYS = 1095


def lifecycle_of(recency_days: pd.Series) -> pd.Series:
    """按 recency 天数判定生命周期（同 2a 的规则）。"""
    def _s(d):
        if pd.isna(d):
            return "未知"
        if d <= ACTIVE_DAYS:
            return "活跃"
        if d <= SLEEPING_DAYS:
            return "沉睡"
        return "流失"
    return recency_days.apply(_s)


# ==== 演示1：TTL 过期随时间推进 ==========================================
def demo_ttl_expiry(conn) -> list[str]:
    L = ["## 演示1：TTL 过期（时间推进，不重算会怎样）\n",
         "带 TTL 的标签，其 expire_at = 打标日 + ttl_days。把\"当前日期\"往后推，",
         "逐步会有标签越过 expire_at 而失效。下表统计不同推进天数下的**过期记录数**：\n"]

    snapshot = pd.Timestamp(json.loads(
        (PREP_DIR / "_snapshot_meta.json").read_text(encoding="utf-8"))["snapshot_date"])

    # 只看有 TTL 的记录（动态标签）
    df = pd.read_sql(
        "SELECT label_id, expire_at FROM user_labels WHERE expire_at IS NOT NULL", conn)
    df["expire_at"] = pd.to_datetime(df["expire_at"])
    total = len(df)

    L.append("| 当前日期(推进) | 已过期记录 | 占带TTL标签 |")
    L.append("|---|---|---|")
    for days in [0, 30, 60, 90, 120, 180, 200]:
        now = snapshot + pd.Timedelta(days=days)
        expired = (df["expire_at"] <= now).sum()
        L.append(f"| +{days}天 ({now.date()}) | {expired:,} | {expired/total:.1%} |")

    L.append("\n**读法**：+30天时 lifecycle(TTL30) 就全部到期；+90天时 TTL90 的一批也到期；")
    L.append("到 +200天，绝大多数动态标签都已过期——**若不重算，标签库里全是失效标签，圈人会圈到错的人**。")

    # 按标签看谁先过期
    per = df.copy()
    per["exp_off"] = (per["expire_at"] - snapshot).dt.days
    g = per.groupby("label_id")["exp_off"].first().sort_values()
    L.append("\n各动态标签的失效时点（打标后天数）：")
    for lid, off in g.items():
        L.append(f"- `{lid}`：+{int(off)}天失效")
    return L


# ==== 演示2：动态标签重算（lifecycle 随时间漂移）=========================
def demo_dynamic_recompute(conn) -> list[str]:
    L = ["\n## 演示2：动态标签重算（lifecycle 随时间漂移）\n",
         "同一批用户，把当前日期往后推，recency 增大，生命周期分布会整体滑向沉睡/流失。",
         "对比\"不重算(停留在旧值)\"和\"重算(反映真实状态)\"：\n"]

    wide = pd.read_csv(next(PREP_DIR.glob("user_table_*.csv")))
    base_recency = wide["recency_days"]

    # 快照时(0天)的分布 = 旧值基准
    L.append("| 当前日期(推进) | 活跃 | 沉睡 | 流失 |")
    L.append("|---|---|---|---|")
    for days in [0, 90, 180, 365, 730]:
        rec = base_recency + days   # 时间推进 → 每个人 recency 增加
        dist = lifecycle_of(rec).value_counts()
        n = len(wide)
        L.append(f"| +{days}天 | {dist.get('活跃',0)/n:.1%} | "
                 f"{dist.get('沉睡',0)/n:.1%} | {dist.get('流失',0)/n:.1%} |")

    L.append("\n**读法**：快照时活跃占 12.2%，到 +365天若重算，活跃会大幅萎缩、流失膨胀。")
    L.append("这说明 lifecycle 是**强动态**标签——若停留在快照旧值，会把早已沉睡的人")
    L.append("继续当\"活跃\"营销，浪费且扰民。这就是为什么它的 TTL 设得最短(30天)。")

    # 量化"不重算的代价"：+365天时，多少人旧值=活跃但真实已非活跃
    rec_new = base_recency + 365
    old = lifecycle_of(base_recency)
    new = lifecycle_of(rec_new)
    drifted = ((old == "活跃") & (new != "活跃")).sum()
    L.append(f"\n**不重算的代价**：+365天后，有 **{drifted:,}** 个用户旧标签仍是\"活跃\"，"
             f"但按真实 recency 已滑出活跃——占原活跃用户的 "
             f"{drifted/(old=='活跃').sum():.1%}。")
    return L


# ==== 演示3：静态标签不动 + 刷新机制对比 =================================
def demo_static_vs_dynamic(conn) -> list[str]:
    L = ["\n## 演示3：静态 vs 动态 —— 管理策略对比\n"]
    meta = pd.read_sql(
        "SELECT label_id, label_name, is_dynamic, ttl_days, update_freq FROM label_meta", conn)
    meta["类型"] = meta["is_dynamic"].map({0: "静态", 1: "动态"})
    meta["TTL"] = meta["ttl_days"].apply(lambda x: "长期有效" if pd.isna(x) else f"{int(x)}天")
    view = meta[["label_id", "label_name", "类型", "TTL", "update_freq"]]
    view.columns = ["label_id", "标签名", "类型", "TTL", "刷新频率"]

    head = "| " + " | ".join(view.columns) + " |"
    sep = "|" + "---|" * len(view.columns)
    rows = ["| " + " | ".join(str(v) for v in r) + " |" for r in view.itertuples(index=False)]
    L += [head, sep] + rows

    L.append("\n**管理策略总结**：")
    L.append("- **静态标签**（identity_label / top_category）：is_dynamic=0，长期有效，")
    L.append("  低频刷新即可（如每季全量重算一次，防止身份/偏好缓慢变化被忽略）。")
    L.append("- **动态标签**（lifecycle / value_tier / rfm_tier 等）：is_dynamic=1，必设 TTL，")
    L.append("  按 update_freq 定期重算并更新 assigned_at/expire_at。")
    L.append("- **TTL 的意义**：给动态标签一个\"保鲜期\"，到期强制重算，")
    L.append("  从机制上杜绝\"用陈旧标签驱动今天运营\"。")
    return L


# ==== 演示4：真实执行一次"过期清理 + 重算"写回库 =========================
def demo_refresh_writeback(conn) -> list[str]:
    """真正对 labels.db 执行一次 lifecycle 的过期清理 + 重算写回，演示完整刷新闭环。"""
    L = ["\n## 演示4：执行一次刷新闭环（DELETE 过期 + 重新 INSERT）\n",
         "以 lifecycle 为例，模拟\"已过去 400 天，触发重算\"：\n"]
    cur = conn.cursor()
    snapshot = pd.Timestamp(json.loads(
        (PREP_DIR / "_snapshot_meta.json").read_text(encoding="utf-8"))["snapshot_date"])
    new_now = snapshot + pd.Timedelta(days=400)

    before = pd.read_sql("SELECT COUNT(*) n FROM user_labels WHERE label_id='lifecycle'", conn)["n"][0]

    # 步骤A: DELETE —— 删除旧的 lifecycle 标签（已过期）
    L.append("**步骤A** `DELETE FROM user_labels WHERE label_id='lifecycle'` —— 清掉旧值")
    cur.execute("DELETE FROM user_labels WHERE label_id='lifecycle'")

    # 步骤B: 用"新当前日期"重算 lifecycle
    wide = pd.read_csv(next(PREP_DIR.glob("user_table_*.csv")))
    new_recency = wide["recency_days"] + 400
    new_life = lifecycle_of(new_recency)
    new_df = pd.DataFrame({
        "user_id": wide["user_id"], "label_id": "lifecycle", "value": new_life,
        "assigned_at": str(new_now.date()),
        "expire_at": str((new_now + pd.Timedelta(days=30)).date()),
    })
    L.append("**步骤B** 用新当前日期(+400天)重算 lifecycle")

    # 步骤C: INSERT —— 写回新值
    L.append("**步骤C** `INSERT` 写回新值（新的 assigned_at 和 expire_at）")
    new_df.to_sql("user_labels", conn, if_exists="append", index=False)
    conn.commit()

    after = pd.read_sql(
        "SELECT value, COUNT(*) n FROM user_labels WHERE label_id='lifecycle' GROUP BY value ORDER BY n DESC", conn)
    L.append(f"\n刷新后 lifecycle 分布（记录数 {before:,} → {new_df.shape[0]:,}）：\n")
    L.append("| 生命周期 | 人数 |\n|---|---|")
    for _, r in after.iterrows():
        L.append(f"| {r['value']} | {r['n']:,} |")
    L.append("\n**这就是动态标签的完整生命周期**：打标 → 到期 → 删旧 → 重算 → 写回，")
    L.append("循环往复。静态标签则跳过这个循环，长期驻留。")
    return L


def main() -> None:
    if not DB_PATH.exists():
        print("未找到 labels.db，请先运行 label_store.py 建库。")
        return
    conn = sqlite3.connect(DB_PATH)
    print("=" * 60)
    print("阶段3 · 动态标签 + TTL 演示")
    print("=" * 60)

    L = ["# 阶段3 · 动态标签 + TTL 演示结果\n",
         "> 方法：模拟\"当前日期\"从快照(2022-01-19)往后推进，观察三类标签的反应。\n"]
    L += demo_ttl_expiry(conn)
    L += demo_dynamic_recompute(conn)
    L += demo_static_vs_dynamic(conn)
    L += demo_refresh_writeback(conn)

    md = "\n".join(L)
    (MGMT_DIR / "dynamic_ttl_demo.md").write_text(md, encoding="utf-8")
    conn.close()
    print("\n" + md)


if __name__ == "__main__":
    main()
