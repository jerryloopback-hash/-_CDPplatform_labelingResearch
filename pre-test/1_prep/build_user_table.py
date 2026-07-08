"""
阶段1 · 数据准备与迷你 OneID (build_user_table.py)
====================================================
职责：
  1. 锚定一个城市，做「三表自洽切片」——避免抽样导致的多表 JOIN 断裂。
  2. 演示「迷你 OneID / 多源打通」：business ↔ review ↔ user 按主键 JOIN。
  3. 聚合成「用户级宽表」（一行一个用户），为阶段2打标签提供原料。

为什么锚定城市？
  Yelp 全量 review 5.3GB、user 3.3GB。若各自抽样前N行，review 里的 user_id
  未必落在 user 抽样中，JOIN 会大量掉行。改为：先选定一个城市的商户，只取
  「这些商户的评论」和「写这些评论的用户」——得到一个完全自洽、且能整体进内存
  的多表切片。这本身就是真实 CDP「以某业务域为锚做身份打通」的缩影。

时间基准（重要）：
  Yelp 数据截止约 2018-10。计算 Recency（最近一次行为距今）时，
  以「数据集内最大评论日期」为快照基准，而非真实 today——否则所有人都会
  被算成"沉睡好几年"。这个快照日期会存入宽表元信息，阶段2 RFM 复用。

用法：
    python build_user_table.py                     # 默认城市 Santa Barbara
    python build_user_table.py --city "New Orleans" # 换文旅属性更强的城市
    python build_user_table.py --min-reviews 3      # 只保留在该城至少评论3次的用户

产出：
    1_prep/user_table_<city>.parquet   用户级宽表
    1_prep/_snapshot_meta.json         快照基准日期等元信息
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

# ---- 路径 ----------------------------------------------------------------
PREP_DIR = Path(__file__).resolve().parent
YELP_DIR = PREP_DIR.parent / "0_data" / "raw" / "yelp"

BUSINESS_F = YELP_DIR / "yelp_academic_dataset_business.json"
REVIEW_F = YELP_DIR / "yelp_academic_dataset_review.json"
USER_F = YELP_DIR / "yelp_academic_dataset_user.json"


# ---- 步骤1：读该城市商户 --------------------------------------------------
def load_city_business(city: str) -> pd.DataFrame:
    """读 business 全表（118MB，可整体进内存），筛出目标城市的商户。"""
    rows = []
    with BUSINESS_F.open(encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    b = pd.DataFrame(rows)
    city_b = b[b["city"] == city].copy()
    print(f"[1] 城市 '{city}' 商户数: {len(city_b):,} / 全量 {len(b):,}")
    return city_b


# ---- 步骤2：流式扫 review，只留这些商户的 --------------------------------
def stream_city_reviews(business_ids: set[str]) -> pd.DataFrame:
    """
    流式逐行扫 5.3GB 的 review，只保留目标商户的评论。
    只保留打标签需要的列，丢弃 text（大且本轮 NLP 后置），控制内存。
    """
    keep = []
    with REVIEW_F.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["business_id"] in business_ids:
                keep.append({
                    "review_id": r["review_id"],
                    "user_id": r["user_id"],
                    "business_id": r["business_id"],
                    "stars": r["stars"],
                    "date": r["date"],
                    "useful": r.get("useful", 0),
                    "funny": r.get("funny", 0),
                    "cool": r.get("cool", 0),
                })
    rv = pd.DataFrame(keep)
    rv["date"] = pd.to_datetime(rv["date"], errors="coerce")
    print(f"[2] 该城市评论数: {len(rv):,} | 独立用户: {rv['user_id'].nunique():,}")
    return rv


# ---- 步骤3：流式扫 user，只留写了这些评论的人 ----------------------------
def stream_users(user_ids: set[str]) -> pd.DataFrame:
    """流式扫 3.3GB 的 user，只保留目标用户，得到其全局画像属性。"""
    keep = []
    with USER_F.open(encoding="utf-8") as f:
        for line in f:
            u = json.loads(line)
            if u["user_id"] in user_ids:
                elite = u.get("elite", "")
                # elite 字段可能是 "2012,2013" 字符串或列表，统一成年数
                if isinstance(elite, str):
                    elite_years = len([x for x in elite.split(",") if x.strip()])
                else:
                    elite_years = len(elite) if elite else 0
                friends = u.get("friends", "")
                if isinstance(friends, str):
                    n_friends = 0 if friends in ("", "None") else len(friends.split(","))
                else:
                    n_friends = len(friends) if friends else 0
                keep.append({
                    "user_id": u["user_id"],
                    "name": u.get("name", ""),
                    "review_count_global": u.get("review_count", 0),
                    "yelping_since": u.get("yelping_since"),
                    "fans": u.get("fans", 0),
                    "elite_years": elite_years,
                    "n_friends": n_friends,
                    "average_stars_global": u.get("average_stars", 0.0),
                    "useful_sent": u.get("useful", 0),
                })
    us = pd.DataFrame(keep)
    us["yelping_since"] = pd.to_datetime(us["yelping_since"], errors="coerce")
    print(f"[3] 命中用户画像: {len(us):,}")
    return us


# ---- 步骤4：聚合成用户级宽表（核心 JOIN） --------------------------------
def build_wide_table(reviews: pd.DataFrame, users: pd.DataFrame,
                     city_business: pd.DataFrame, snapshot) -> pd.DataFrame:
    """
    以用户为粒度聚合：
      - 来自该城 review 的行为特征（R/F/代理M/评价风格）
      - 来自 user 表的全局属性
      - 来自 business.categories 的品类偏好（top 品类）
    """
    # 4a. 用户在该城的评论行为聚合
    g = reviews.groupby("user_id")
    beh = pd.DataFrame({
        "city_review_count": g.size(),                       # F: 频率
        "last_review_date": g["date"].max(),                 # 用于算 R
        "first_review_date": g["date"].min(),
        "avg_stars_given": g["stars"].mean(),                # 评价风格
        "useful_received": g["useful"].sum(),                # 代理 M 之一
        "n_business_reviewed": g["business_id"].nunique(),   # 逛店广度
    }).reset_index()

    # R: 最近一次评论距快照基准的天数（越小越活跃）
    beh["recency_days"] = (snapshot - beh["last_review_date"]).dt.days
    # 关系时长：首末评论跨度（天）
    beh["tenure_days"] = (beh["last_review_date"] - beh["first_review_date"]).dt.days

    # 4b. 品类偏好：把每条评论关联到商户的 categories，取该用户的 top 品类
    biz_cat = city_business[["business_id", "categories"]].copy()
    rc = reviews[["user_id", "business_id"]].merge(biz_cat, on="business_id", how="left")
    rc["categories"] = rc["categories"].fillna("")
    # 炸开品类字符串 "Mexican, Burgers" -> 多行
    rc = rc.assign(cat=rc["categories"].str.split(", ")).explode("cat")
    rc = rc[rc["cat"].str.len() > 0]
    top_cat = (rc.groupby("user_id")["cat"]
               .agg(lambda s: s.value_counts().idxmax() if len(s) else None)
               .rename("top_category").reset_index())

    # 4c. 三表 JOIN（迷你 OneID：user_id 是打通主键）
    wide = beh.merge(users, on="user_id", how="left")
    wide = wide.merge(top_cat, on="user_id", how="left")
    return wide


def main() -> None:
    parser = argparse.ArgumentParser(description="阶段1 用户宽表构建")
    parser.add_argument("--city", default="Santa Barbara", help="锚点城市")
    parser.add_argument("--min-reviews", type=int, default=1,
                        help="只保留在该城评论数≥此值的用户")
    args = parser.parse_args()

    for f in (BUSINESS_F, REVIEW_F, USER_F):
        if not f.exists():
            print(f"[缺文件] {f}\n请先解压 Yelp tar（见阶段0）。")
            return

    print("=" * 60)
    print(f"阶段1 · 构建用户宽表 | 锚点城市: {args.city}")
    print("=" * 60)

    city_b = load_city_business(args.city)
    if city_b.empty:
        print("该城市无商户，请换 --city（用 load_data 探测城市名）。")
        return
    biz_ids = set(city_b["business_id"])

    reviews = stream_city_reviews(biz_ids)
    if reviews.empty:
        print("该城市无评论。")
        return

    # 快照基准 = 该切片内最大评论日期
    snapshot = reviews["date"].max()
    print(f"[*] 快照基准日期(算 Recency 用): {snapshot.date()}")

    user_ids = set(reviews["user_id"])
    users = stream_users(user_ids)

    wide = build_wide_table(reviews, users, city_b, snapshot)

    if args.min_reviews > 1:
        before = len(wide)
        wide = wide[wide["city_review_count"] >= args.min_reviews]
        print(f"[4] 过滤 min_reviews≥{args.min_reviews}: {before:,} → {len(wide):,}")

    # 保存（用 CSV：pandas 自带、零依赖，13万行规模完全够用；后续阶段直接 read_csv）
    city_slug = args.city.replace(" ", "_")
    out = PREP_DIR / f"user_table_{city_slug}.csv"
    wide.to_csv(out, index=False, encoding="utf-8-sig")
    meta = {
        "city": args.city,
        "snapshot_date": str(snapshot.date()),
        "n_users": int(len(wide)),
        "n_business": int(len(city_b)),
        "n_reviews": int(len(reviews)),
        "min_reviews": args.min_reviews,
        "columns": list(wide.columns),
    }
    (PREP_DIR / "_snapshot_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n[5] 用户宽表已保存: {out.name} ({len(wide):,} 用户 × {len(wide.columns)} 列)")
    print("\n=== 宽表字段 ===")
    print("\n".join(f"  {c}" for c in wide.columns))
    print("\n=== 前5行预览 ===")
    with pd.option_context("display.max_columns", None, "display.width", 200):
        print(wide.head().to_string())
    print("\n=== 数值列描述 ===")
    print(wide.describe().to_string())


if __name__ == "__main__":
    main()
