"""Bước 1c: hợp nhất data/raw/*.csv, loại trùng/ngắn/đa chuyên mục -> data/processed/dataset.csv
Chạy: python src/clean_merge.py [--max-per-class 2000]
"""
import argparse, hashlib, re
import pandas as pd
from config import *


def key(s):
    return hashlib.md5(re.sub(r"\s+", " ", str(s).lower()).strip().encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-per-class", type=int, default=2000)
    ap.add_argument("--min-words", type=int, default=60)
    a = ap.parse_args()

    files = sorted(RAW_DIR.glob("*.csv"))
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    print("Ban đầu:", len(df))
    df = df.dropna(subset=["content", "label"])
    df["title"] = df["title"].fillna("")
    df = df[df["label"].isin(LABELS)]

    df["ckey"] = df["content"].map(key)
    df["tkey"] = df["title"].map(key)
    # bài đăng ở nhiều chuyên mục (cùng url/nội dung nhưng khác nhãn) -> bỏ hết
    for k in ("url", "ckey"):
        multi = df.groupby(k)["label"].nunique()
        df = df[~df[k].isin(multi[multi > 1].index)]
    # trùng lặp trong và giữa các nguồn
    df = df.drop_duplicates("url").drop_duplicates("ckey")
    df = df[df["title"].eq("") | ~df.duplicated("tkey")]
    # quá ngắn
    df = df[df["content"].str.split().str.len() >= a.min_words]
    # cân bằng: tối đa N bài/nhóm
    parts = []
    for lab, g in df.groupby("label"):
        g = g.sample(frac=1, random_state=RANDOM_STATE)
        parts.append(g.head(a.max_per_class))
    df = pd.concat(parts).drop(columns=["ckey", "tkey"]).reset_index(drop=True)

    PROC_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATASET_CSV, index=False, encoding="utf-8-sig")
    print("Sau làm sạch:", len(df))
    print(pd.crosstab(df["label"], df["source"]))


if __name__ == "__main__":
    main()
