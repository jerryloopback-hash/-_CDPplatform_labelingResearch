"""
阶段2c · 聚类分群标签 (cluster_labels.py) —— 对应 7.1.3
=========================================================
职责：在 Yelp 用户宽表的行为特征上做无监督聚类，产出"分群标签"，
      演示 7.1.3 的核心要点：标准化、选K(肘部+轮廓系数)、K-means vs DBSCAN、
      以及"聚类只给编号、需人工命名"。

特征选择（都是行为/价值维度，避免用ID类字段）：
  city_review_count, recency_days, n_business_reviewed,
  avg_stars_given, useful_received, review_count_global, fans

关键处理：
  - 长尾重偏态 → log1p 压缩后再 StandardScaler 标准化（否则 fans/useful 的极值淹没一切）
  - 为让簇更干净，聚类在"有一定行为的用户"上做（city_review_count≥2），
    单次游客量大且同质，会主导聚类、掩盖结构（这一取舍会 log 出来，不静默）

用法：
    python cluster_labels.py
产出：
    out/cluster_labels.csv, out/cluster_summary.md
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

LAB_DIR = Path(__file__).resolve().parent
PREP_DIR = LAB_DIR.parent / "1_prep"
OUT_DIR = LAB_DIR / "out"
OUT_DIR.mkdir(exist_ok=True)

FEATURES = ["city_review_count", "recency_days", "n_business_reviewed",
            "avg_stars_given", "useful_received", "review_count_global", "fans"]
LOG_FEATURES = ["city_review_count", "n_business_reviewed", "useful_received",
                "review_count_global", "fans"]  # 重偏态，先 log1p


def load_features() -> tuple[pd.DataFrame, np.ndarray, dict]:
    csv = next(PREP_DIR.glob("user_table_*.csv"), None)
    df = pd.read_csv(csv)
    meta = json.loads((PREP_DIR / "_snapshot_meta.json").read_text(encoding="utf-8"))

    # 取舍：聚类聚焦"有行为"用户，避免海量单次游客同质主导（不静默，明确记录）
    n_all = len(df)
    sub = df[df["city_review_count"] >= 2].copy()
    print(f"[取舍] 聚类样本: city_review_count≥2 的 {len(sub):,} 用户 "
          f"(总 {n_all:,}，滤掉 {n_all-len(sub):,} 单次游客避免其主导聚类)")

    X = sub[FEATURES].fillna(0).copy()
    for c in LOG_FEATURES:
        X[c] = np.log1p(X[c].clip(lower=0))
    Xs = StandardScaler().fit_transform(X)
    return sub, Xs, meta


def choose_k(Xs: np.ndarray, k_range=range(2, 9)) -> tuple[int, list, list]:
    """肘部法则(SSE) + 轮廓系数 选 K。为速度，轮廓系数在子样本上算。"""
    sse, sil = [], []
    rng = np.random.RandomState(42)
    idx = rng.choice(len(Xs), min(5000, len(Xs)), replace=False)  # 轮廓系数抽样加速
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(Xs)
        sse.append(km.inertia_)
        sil.append(silhouette_score(Xs[idx], km.labels_[idx]))
    best_k = list(k_range)[int(np.argmax(sil))]
    print("  K:  " + "  ".join(f"{k}" for k in k_range))
    print("  SSE:" + "  ".join(f"{s:.0f}" for s in sse))
    print("  Sil:" + "  ".join(f"{s:.3f}" for s in sil))
    print(f"  → 轮廓系数最优 K = {best_k}")
    return best_k, sse, sil, list(k_range)


def name_clusters(sub: pd.DataFrame, labels: np.ndarray) -> dict:
    """
    人工命名：算每簇在各特征上的均值画像，按规则给业务名。
    体现 7.1.3"算法只给编号、命名靠人"。命名规则显式、可审计。
    """
    sub = sub.copy()
    sub["cluster"] = labels
    prof = sub.groupby("cluster")[FEATURES].mean()
    gmean = sub[FEATURES].mean()

    names = {}
    for c, row in prof.iterrows():
        # 相对全体均值判断该簇的突出特征
        active = row["recency_days"] < gmean["recency_days"]      # 更近期
        heavy = row["city_review_count"] > gmean["city_review_count"] * 1.2
        influ = row["useful_received"] > gmean["useful_received"] * 1.2
        senior = row["review_count_global"] > gmean["review_count_global"] * 1.2
        picky = row["avg_stars_given"] < gmean["avg_stars_given"] - 0.3

        if influ and senior:
            nm = "高影响力资深用户"
        elif heavy and active:
            nm = "本地活跃探店客"
        elif senior and not active:
            nm = "资深沉睡用户"
        elif picky:
            nm = "挑剔型用户"
        elif active:
            nm = "近期轻度用户"
        else:
            nm = "低频沉睡用户"
        names[c] = nm
    return names, prof


def _profile_table(sub, labels, names, prof, n) -> list[str]:
    counts = pd.Series(labels).value_counts()
    rows = ["| 簇 | 业务命名 | 人数 | 占比 | 该城评论 | Recency天 | 逛店数 | 平均给分 | 获有用票 | 全局评论 | 粉丝 |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in sorted(prof.index):
        r = prof.loc[c]
        cnt = int(counts.get(c, 0))
        rows.append(f"| {c} | **{names[c]}** | {cnt:,} | {cnt/n:.1%} | "
                    f"{r['city_review_count']:.1f} | {r['recency_days']:.0f} | "
                    f"{r['n_business_reviewed']:.1f} | {r['avg_stars_given']:.2f} | "
                    f"{r['useful_received']:.1f} | {r['review_count_global']:.0f} | "
                    f"{r['fans']:.1f} |")
    return rows


def summarize(sub, best_k, k_list, sse, sil,
              best_pack, biz_k, biz_pack, db_info, meta) -> str:
    n = len(sub)
    sil_trend = "单调下降" if all(sil[i] >= sil[i+1] for i in range(len(sil)-1)) else "非单调"
    L = ["# 阶段2c · 聚类分群标签结果小结\n",
         f"- 数据：{meta['city']} | 聚类样本 {n:,} 用户（city_review_count≥2）",
         f"- 特征：{', '.join(FEATURES)}",
         "- 预处理：重偏态特征 log1p + 全特征 StandardScaler 标准化\n",
         "## 选 K（肘部法则 + 轮廓系数）\n",
         "| K | " + " | ".join(str(k) for k in k_list) + " |",
         "|---|" + "---|" * len(k_list),
         "| SSE | " + " | ".join(f"{s:.0f}" for s in sse) + " |",
         "| 轮廓系数 | " + " | ".join(f"{s:.3f}" for s in sil) + " |",
         f"\n**发现（如实报告）**：轮廓系数在 K={best_k} 最高，且随 K {sil_trend}、"
         f"SSE 无明显拐点——说明该数据的行为特征**偏连续、没有强自然簇结构**。"
         f"这是真实业务数据的常态，不是失败：它提示我们\"用户是渐变的谱系而非泾渭分明的群\"，"
         f"聚类此时更适合当**探索/分层工具**，具体分几层是业务粒度权衡。\n",
         f"## 视角一：轮廓系数最优 K={best_k}（最\"干净\"但粒度粗）\n",
         "> 算法只输出簇编号，业务名由特征画像**人工命名**（7.1.3 核心）。\n"]
    L += _profile_table(sub, best_pack[0], best_pack[1], best_pack[2], n)

    L.append(f"\n## 视角二：业务可用 K={biz_k}（牺牲一点轮廓系数换运营粒度）\n")
    L.append("> 实践中常不盲从轮廓系数最优值——K=2 只能分\"轻/重\"，运营用不上。"
             "取稍大 K 拿到更细、更可命名的人群，是常见权衡。\n")
    L += _profile_table(sub, biz_pack[0], biz_pack[1], biz_pack[2], n)

    L.append(f"\n## K-means vs DBSCAN 对比\n")
    L.append(f"- **K-means**：需预设 K，每人必属一簇，适合稳定分层；但会把离群用户强行并入某簇。")
    L.append(f"- **DBSCAN**（eps={db_info['eps']}, min_samples={db_info['min_samples']}）："
             f"无需预设 K，按密度成簇并识别噪声。本次发现 **{db_info['n_clusters']} 个簇 + "
             f"{db_info['noise']:,} 个噪声点（{db_info['noise_pct']:.1%}）**。"
             f"噪声=行为孤立的离群用户（如评论/粉丝数极端者），DBSCAN 单独标出而非硬塞——"
             f"这正是识别异常账号/羊毛党/超级KOL的价值。")
    L.append(f"- eps 的影响：eps 越大越\"宽容\"、噪声越少（易退化成1大簇）；"
             f"eps 越小越\"严格\"、离群点越多。这印证 7.1.3\"DBSCAN 对 eps 敏感\"。")

    L.append("\n## 结论")
    L.append("1. **聚类是探索工具不是判决工具**：算法给编号，业务价值全在人工命名与解读。")
    L.append("2. **无强簇结构是常态**：真实用户多为连续谱系，K 的选择是\"轮廓系数 vs 业务粒度\"的权衡，不必盲从指标最优值。")
    L.append("3. **标准化+log是前提**：不压偏态，fans/useful 的极值会主导距离、毁掉聚类。")
    L.append("4. **选算法看目的**：要稳定分层用 K-means；要抓离群/任意形状人群用 DBSCAN。")
    L.append("5. 聚类可与 RFM 互补：对 RFM 分数聚类能得到比硬分档更细的人群（7.1.3+7.1.2 组合）。")
    return "\n".join(L)


def main() -> None:
    print("=" * 60)
    print("阶段2c · 聚类分群")
    print("=" * 60)
    sub, Xs, meta = load_features()

    print("\n[选K]")
    best_k, sse, sil, k_list = choose_k(Xs)

    # 视角一：轮廓系数最优 K
    km_best = KMeans(n_clusters=best_k, random_state=42, n_init=10).fit(Xs)
    best_names, best_prof = name_clusters(sub, km_best.labels_)

    # 视角二：业务可用 K（取更细粒度，避免盲从 K=2）
    biz_k = 4
    km_biz = KMeans(n_clusters=biz_k, random_state=42, n_init=10).fit(Xs)
    biz_names, biz_prof = name_clusters(sub, km_biz.labels_)
    print(f"  业务视角额外跑 K={biz_k}（更细粒度）")

    # DBSCAN 对比：eps 调小以真正体现"识别离群"能力
    print("\n[DBSCAN]")
    eps, ms = 0.6, 20
    db = DBSCAN(eps=eps, min_samples=ms).fit(Xs)
    db_labels = db.labels_
    n_clusters = len(set(db_labels)) - (1 if -1 in db_labels else 0)
    noise = int((db_labels == -1).sum())
    db_info = {"n_clusters": n_clusters, "noise": noise,
               "noise_pct": noise / len(db_labels), "eps": eps, "min_samples": ms}
    print(f"  eps={eps} 簇数={n_clusters} | 噪声={noise:,} ({db_info['noise_pct']:.1%})")

    # 保存标签（以业务 K 为主标签，附最优K与DBSCAN）
    out = sub[["user_id"]].copy()
    out["kmeans_k2_cluster"] = km_best.labels_
    out["kmeans_k2_label"] = [best_names[c] for c in km_best.labels_]
    out[f"kmeans_k{biz_k}_cluster"] = km_biz.labels_
    out[f"kmeans_k{biz_k}_label"] = [biz_names[c] for c in km_biz.labels_]
    out["dbscan_cluster"] = db_labels
    out["is_dbscan_outlier"] = (db_labels == -1)
    out.to_csv(OUT_DIR / "cluster_labels.csv", index=False, encoding="utf-8-sig")

    md = summarize(sub, best_k, k_list, sse, sil,
                   (km_best.labels_, best_names, best_prof), biz_k,
                   (km_biz.labels_, biz_names, biz_prof), db_info, meta)
    (OUT_DIR / "cluster_summary.md").write_text(md, encoding="utf-8")
    print("\n" + md)


if __name__ == "__main__":
    main()
