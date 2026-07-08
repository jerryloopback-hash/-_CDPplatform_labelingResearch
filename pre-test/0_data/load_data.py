"""
阶段0 · 数据加载脚本 (load_data.py)
====================================
职责：加载选定的公开数据集，打印基本统计，验证数据可用性。
本轮选型（见 数据集评估表.md）：
  - Yelp Open Dataset        : 主锚点（多业态 + 行为 + 文本 + 多表打通）
  - UCI Online Retail II     : 补充（真实金额，用于标准 RFM 的 Monetary）

设计要点：
  - Yelp 的 JSON 文件极大（解压后约 8.65GB），本脚本**按行流式读取 + 抽样**，
    绝不一次性 load 进内存，普通笔记本也能跑。
  - 数据尚未下载时，脚本会打印清晰的"缺文件"提示与下载指引，而不是报错崩溃。
  - 每个 loader 都返回 pandas.DataFrame，供后续阶段 import 复用。

用法：
    python load_data.py                 # 加载全部、打印诊断
    python load_data.py --yelp-sample 50000   # 每个 Yelp 文件只抽样 5万行

目录约定：
    0_data/raw/yelp/  business.json review.json user.json checkin.json tip.json
    0_data/raw/uci/   online_retail_II.xlsx  (或 .csv)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

# ---- 路径约定 ------------------------------------------------------------
DATA_DIR = Path(__file__).resolve().parent
RAW_DIR = DATA_DIR / "raw"
YELP_DIR = RAW_DIR / "yelp"
UCI_DIR = RAW_DIR / "uci"

YELP_FILES = ["business", "review", "user", "checkin", "tip"]


# ---- 通用工具 ------------------------------------------------------------
def _missing(path: Path, hint: str) -> None:
    """文件缺失时打印统一格式的提示（不抛异常，方便先看整体情况）。"""
    print(f"  [缺文件] {path}")
    print(f"           {hint}")


def read_json_lines(path: Path, sample: int | None = None) -> pd.DataFrame:
    """
    按行读取 Yelp 的 JSON-Lines 文件（每行一个 JSON 对象）。
    sample=None 读全部；sample=N 只读前 N 行（流式，不占额外内存）。
    """
    if not path.exists():
        _missing(path, "Yelp 数据未下载。见 数据集评估表.md 第2.1节获取方式。")
        return pd.DataFrame()

    rows = []
    with path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if sample is not None and i >= sample:
                break
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return pd.DataFrame(rows)


def load_yelp(sample: int | None = None) -> dict[str, pd.DataFrame]:
    """加载 Yelp 五张表，返回 {表名: DataFrame}。"""
    print("\n=== Yelp Open Dataset ===")
    tables: dict[str, pd.DataFrame] = {}
    for name in YELP_FILES:
        # 官方文件名形如 yelp_academic_dataset_business.json，兼容简写
        candidates = [
            YELP_DIR / f"{name}.json",
            YELP_DIR / f"yelp_academic_dataset_{name}.json",
        ]
        path = next((p for p in candidates if p.exists()), candidates[0])
        df = read_json_lines(path, sample=sample)
        tables[name] = df
        if not df.empty:
            print(f"  {name:9s}: {len(df):>8,} 行 | 列: {list(df.columns)[:6]}...")
    return tables


def load_uci() -> pd.DataFrame:
    """加载 UCI Online Retail II（xlsx 优先，兼容 csv）。"""
    print("\n=== UCI Online Retail II ===")
    xlsx = next(iter(UCI_DIR.glob("*.xlsx")), None)
    csv = next(iter(UCI_DIR.glob("*.csv")), None)

    if xlsx is not None:
        # Online Retail II 的 xlsx 常含两个 sheet（2009-2010, 2010-2011），合并
        sheets = pd.read_excel(xlsx, sheet_name=None)
        df = pd.concat(sheets.values(), ignore_index=True)
    elif csv is not None:
        df = pd.read_csv(csv, encoding="ISO-8859-1")
    else:
        _missing(UCI_DIR / "online_retail_II.xlsx",
                 "UCI 数据未下载。见 数据集评估表.md 第2.2节获取方式。")
        return pd.DataFrame()

    print(f"  raw: {len(df):>8,} 行 | 列: {list(df.columns)}")
    return df


# ---- 诊断打印 ------------------------------------------------------------
def diagnose_yelp(tables: dict[str, pd.DataFrame]) -> None:
    review = tables.get("review", pd.DataFrame())
    user = tables.get("user", pd.DataFrame())
    if not review.empty and "date" in review.columns:
        dt = pd.to_datetime(review["date"], errors="coerce")
        print("\n  [诊断] review 时间跨度:",
              dt.min(), "→", dt.max())
        print("  [诊断] 独立用户数(review):", review["user_id"].nunique(),
              "| 独立商户数:", review["business_id"].nunique())
    if not user.empty and "review_count" in user.columns:
        print("  [诊断] user.review_count 描述:")
        print(user["review_count"].describe().to_string().replace("\n", "\n         "))


def diagnose_uci(df: pd.DataFrame) -> None:
    if df.empty:
        return
    # 兼容 Online Retail II 的列名差异（Invoice / InvoiceNo, Price / UnitPrice, Customer ID / CustomerID）
    cols = {c.lower().replace(" ", ""): c for c in df.columns}
    date_col = cols.get("invoicedate")
    cust_col = cols.get("customerid") or cols.get("customer")
    if date_col:
        dt = pd.to_datetime(df[date_col], errors="coerce")
        print("\n  [诊断] 交易时间跨度:", dt.min(), "→", dt.max())
    if cust_col:
        na = df[cust_col].isna().mean()
        print(f"  [诊断] CustomerID 缺失率: {na:.1%} (缺失行无法归属用户，RFM 前需剔除)")
        print(f"  [诊断] 独立客户数: {df[cust_col].nunique():,}")


# ---- 主流程 --------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="pre-test 阶段0 数据加载")
    parser.add_argument("--yelp-sample", type=int, default=None,
                        help="每个 Yelp 文件抽样行数（默认读全部）")
    args = parser.parse_args()

    print("=" * 60)
    print("pre-test 阶段0 · 数据加载与诊断")
    print("=" * 60)
    print("原始数据目录:", RAW_DIR)

    if not RAW_DIR.exists():
        print("\n[提示] raw/ 目录尚不存在。请先创建并放入数据：")
        print(f"       {YELP_DIR}  ← 放 Yelp 的 5 个 json")
        print(f"       {UCI_DIR}   ← 放 UCI online_retail_II.xlsx")
        print("       下载方式见 数据集评估表.md。")
        return

    yelp = load_yelp(sample=args.yelp_sample)
    diagnose_yelp(yelp)

    uci = load_uci()
    diagnose_uci(uci)

    print("\n" + "=" * 60)
    print("加载完成。后续阶段可 `from load_data import load_yelp, load_uci` 复用。")
    print("=" * 60)


if __name__ == "__main__":
    sys.exit(main())
