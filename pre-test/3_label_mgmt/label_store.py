"""
阶段3 · SQLite 标签库最小实现 (label_store.py)
================================================
职责：把阶段2打出的标签，纳入一个真实的"标签库"统一管理。

为什么用 SQLite（面向初学者）：
  - SQLite 不是需要装服务器的数据库，它**就是一个文件** labels.db，像 CSV 一样躺在文件夹里。
  - Python 自带 sqlite3 模块，无需安装任何东西；pandas 一行 to_sql/read_sql 即可读写。
  - 我们只用到 4 句基本 SQL：CREATE(建表) / INSERT(写入，这里用 to_sql 代劳) /
    SELECT(查询) / DELETE(删除)。每句都在代码里注释解释。

两张表（一对多设计，见 标签元数据设计.md）：
  - label_meta   : 一行一个标签的"身份证"（少量行）
  - user_labels  : 一行一个"用户-标签-取值"（海量行），用 label_id 关联 label_meta

用法：
    python label_store.py          # 建库 + 写入所有标签 + 演示查询
产出：
    3_label_mgmt/labels.db         # SQLite 标签库文件
    3_label_mgmt/label_store_demo.md  # 查询演示结果
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pandas as pd

MGMT_DIR = Path(__file__).resolve().parent
PREP_DIR = MGMT_DIR.parent / "1_prep"
OUT_DIR = MGMT_DIR.parent / "2_labeling" / "out"
DB_PATH = MGMT_DIR / "labels.db"


# ==== 标签元数据（对应 标签元数据设计.md 第3节的静态/动态归类）============
LABEL_META = [
    # label_id, name, l1, l2, type, method, is_dynamic, ttl_days, freq, value_type, interpretable, confidence, note
    ("identity_label", "身份标签", "用户身份域", "身份等级", "规则模型", "规则", 0, None, "每月", "类别", 1, 1.0, "基于elite/fans历史累积"),
    ("value_tier", "价值分层", "用户价值域", "价值分层", "规则模型", "规则", 1, 90, "每季", "类别", 1, 1.0, "优先级消解后唯一档"),
    ("rfm_tier", "RFM分层", "用户价值域", "价值分层", "规则模型", "RFM", 1, 90, "每季", "类别", 1, 1.0, "Yelp代理M=useful_received"),
    ("lifecycle", "生命周期", "用户状态域", "生命周期", "规则模型", "规则", 1, 30, "每月", "类别", 1, 1.0, "最敏感,月度必刷"),
    ("top_category", "偏好品类", "用户偏好域", "品类偏好", "事实", "统计", 0, None, "每季", "类别", 1, 1.0, "评论最多的商户品类"),
    ("is_local_explorer", "本地高频探店", "用户行为域", "探店行为", "规则模型", "规则", 1, 90, "每季", "布尔", 1, 1.0, "评论≥5且逛店≥5"),
    ("kmeans_label", "行为分群", "人群结构域", "行为分群", "规则模型", "聚类", 1, 180, "每半年", "类别", 0, 0.8, "K=4人工命名,不可逐维解释"),
    ("is_dbscan_outlier", "行为离群", "人群结构域", "行为分群", "规则模型", "聚类", 1, 90, "每季", "布尔", 0, 0.7, "DBSCAN噪声点=离群用户"),
]
META_COLS = ["label_id", "label_name", "category_l1", "category_l2", "label_type",
             "method", "is_dynamic", "ttl_days", "update_freq", "value_type",
             "interpretable", "confidence", "note"]


def build_meta_df() -> pd.DataFrame:
    return pd.DataFrame(LABEL_META, columns=META_COLS)


def df_to_md(df: pd.DataFrame) -> str:
    """无依赖的 DataFrame → markdown 表格（替代 to_markdown，免装 tabulate）。"""
    head = "| " + " | ".join(str(c) for c in df.columns) + " |"
    sep = "|" + "---|" * len(df.columns)
    rows = ["| " + " | ".join(str(v) for v in r) + " |"
            for r in df.itertuples(index=False)]
    return "\n".join([head, sep] + rows)


# ==== 组装 user_labels（长表：user_id, label_id, value）===================
def assemble_user_labels() -> tuple[pd.DataFrame, str]:
    """把阶段2 三个结果 CSV 融合成一张"长表"（每行一个用户-标签-取值）。"""
    meta = json.loads((PREP_DIR / "_snapshot_meta.json").read_text(encoding="utf-8"))
    snapshot = meta["snapshot_date"]

    rule = pd.read_csv(OUT_DIR / "rule_labels.csv")
    rfm = pd.read_csv(OUT_DIR / "rfm_yelp.csv")
    clu = pd.read_csv(OUT_DIR / "cluster_labels.csv")

    frames = []

    def add(df, col, label_id):
        t = df[["user_id", col]].dropna().copy()
        t.columns = ["user_id", "value"]
        t["value"] = t["value"].astype(str)
        t["label_id"] = label_id
        frames.append(t)

    add(rule, "identity_label", "identity_label")
    add(rule, "value_tier", "value_tier")
    add(rule, "lifecycle", "lifecycle")
    # is_local_explorer 是布尔，只保留 True 的用户（打标=命中）
    le = rule[rule["is_local_explorer"] == True][["user_id"]].copy()
    le["value"] = "是"; le["label_id"] = "is_local_explorer"
    frames.append(le)

    add(rfm, "tier_fixed", "rfm_tier")  # 用固定阈值版（低频下更稳）
    add(clu, "kmeans_k4_label", "kmeans_label")
    out = clu[clu["is_dbscan_outlier"] == True][["user_id"]].copy()
    out["value"] = "是"; out["label_id"] = "is_dbscan_outlier"
    frames.append(out)

    # top_category 来自宽表
    wide = pd.read_csv(next(PREP_DIR.glob("user_table_*.csv")))
    add(wide, "top_category", "top_category")

    long = pd.concat(frames, ignore_index=True)
    long["assigned_at"] = snapshot
    return long, snapshot


# ==== 建库：CREATE TABLE + 写入 ==========================================
def build_db() -> None:
    if DB_PATH.exists():
        DB_PATH.unlink()  # 每次重建，保证可复现
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    # --- SQL①: CREATE TABLE 建"标签元数据"表 ---
    # 每个字段声明类型；label_id 设为主键(PRIMARY KEY)保证标签不重复
    cur.execute("""
        CREATE TABLE label_meta (
            label_id     TEXT PRIMARY KEY,
            label_name   TEXT,
            category_l1  TEXT,
            category_l2  TEXT,
            label_type   TEXT,
            method       TEXT,
            is_dynamic   INTEGER,
            ttl_days     INTEGER,
            update_freq  TEXT,
            value_type   TEXT,
            interpretable INTEGER,
            confidence   REAL,
            note         TEXT
        )""")

    # --- SQL②: CREATE TABLE 建"用户-标签值"表 ---
    # assigned_at=打标日期; expire_at=过期日期(由TTL算，静态标签为NULL)
    cur.execute("""
        CREATE TABLE user_labels (
            user_id     TEXT,
            label_id    TEXT,
            value       TEXT,
            assigned_at TEXT,
            expire_at   TEXT
        )""")
    conn.commit()

    # 写入元数据（pandas.to_sql 帮我们生成 INSERT，省去手写）
    meta_df = build_meta_df()
    meta_df.to_sql("label_meta", conn, if_exists="append", index=False)

    # 组装并写入用户标签，同时按 TTL 计算 expire_at
    long, snapshot = assemble_user_labels()
    ttl_map = dict(zip(meta_df["label_id"], meta_df["ttl_days"]))
    snap_ts = pd.Timestamp(snapshot)
    def _expire(lid):
        ttl = ttl_map.get(lid)
        return None if pd.isna(ttl) else str((snap_ts + pd.Timedelta(days=int(ttl))).date())
    long["expire_at"] = long["label_id"].map(_expire)
    long.to_sql("user_labels", conn, if_exists="append", index=False)

    print(f"[建库] {DB_PATH.name}")
    print(f"  label_meta : {len(meta_df)} 个标签")
    print(f"  user_labels: {len(long):,} 条用户-标签记录 | 打标基准 {snapshot}")
    conn.close()


# ==== 查询演示（4 类基本操作）============================================
def demo_queries() -> str:
    conn = sqlite3.connect(DB_PATH)
    L = ["# 阶段3 · SQLite 标签库查询演示\n",
         f"标签库文件：`labels.db`\n"]

    # 演示1: SELECT —— 按标签圈人（取"高影响力VIP"用户）
    L.append("## 演示1：按标签圈人（SELECT + WHERE）\n")
    L.append("SQL：`SELECT user_id FROM user_labels WHERE label_id='value_tier' AND value='高影响力VIP'`\n")
    q1 = pd.read_sql(
        "SELECT user_id FROM user_labels WHERE label_id='value_tier' AND value='高影响力VIP'", conn)
    L.append(f"→ 圈出 **{len(q1):,}** 个高影响力VIP用户（前3：{', '.join(q1['user_id'].head(3))}）\n")

    # 演示2: 算覆盖率（COUNT + GROUP BY）
    L.append("## 演示2：算各标签覆盖率（COUNT + GROUP BY）\n")
    total_users = pd.read_sql("SELECT COUNT(DISTINCT user_id) n FROM user_labels", conn)["n"][0]
    cov = pd.read_sql("""
        SELECT label_id, COUNT(DISTINCT user_id) AS n_users
        FROM user_labels GROUP BY label_id ORDER BY n_users DESC""", conn)
    cov["coverage"] = (cov["n_users"] / total_users).round(3)
    L.append(f"总用户数：{total_users:,}\n")
    L.append("| label_id | 覆盖用户数 | 覆盖率 |\n|---|---|---|")
    for _, r in cov.iterrows():
        L.append(f"| {r['label_id']} | {r['n_users']:,} | {r['coverage']:.1%} |")

    # 演示3: JOIN —— 圈人时带出标签的元数据（可解释性/置信度）
    L.append("\n## 演示3：圈人并带出标签元信息（两表 JOIN）\n")
    L.append("SQL：`SELECT ul.value, COUNT(*) ... JOIN label_meta lm ON ul.label_id=lm.label_id`\n")
    q3 = pd.read_sql("""
        SELECT ul.value AS 分群, COUNT(*) AS 人数, lm.confidence AS 置信度, lm.interpretable AS 可解释
        FROM user_labels ul JOIN label_meta lm ON ul.label_id = lm.label_id
        WHERE ul.label_id = 'kmeans_label'
        GROUP BY ul.value ORDER BY 人数 DESC""", conn)
    L.append(df_to_md(q3))

    # 演示4: 渲染标签树（从 label_meta 的类目字段）
    L.append("\n## 演示4：从元数据渲染标签树\n")
    tree = pd.read_sql(
        "SELECT category_l1, category_l2, label_id, label_name, is_dynamic, ttl_days FROM label_meta ORDER BY category_l1, category_l2", conn)
    lines = ["```"]
    last1 = last2 = None
    for _, r in tree.iterrows():
        if r["category_l1"] != last1:
            lines.append(f"├─ {r['category_l1']}"); last1 = r["category_l1"]; last2 = None
        if r["category_l2"] != last2:
            lines.append(f"│   ├─ {r['category_l2']}"); last2 = r["category_l2"]
        dyn = "动态" if r["is_dynamic"] else "静态"
        ttl = f"TTL{int(r['ttl_days'])}d" if pd.notna(r["ttl_days"]) else "长期"
        lines.append(f"│   │    └─ {r['label_name']}({r['label_id']}) [{dyn}·{ttl}]")
    lines.append("```")
    L.append("\n".join(lines))

    conn.close()
    return "\n".join(L)


def main() -> None:
    print("=" * 60)
    print("阶段3 · 构建 SQLite 标签库")
    print("=" * 60)
    build_db()
    md = demo_queries()
    (MGMT_DIR / "label_store_demo.md").write_text(md, encoding="utf-8")
    print("\n" + md)


if __name__ == "__main__":
    main()
