"""Bước 2+3: chia 80/20 có phân tầng, sau đó tiền xử lý (tạo cột text_clean, text_seg, text).
Chạy: python src/prepare.py
"""
import re
import pandas as pd
from sklearn.model_selection import train_test_split
from config import *
from preprocess import clean_text, segment_text, remove_stopwords

try:
    from tqdm import tqdm
except ImportError:
    tqdm = lambda x, **k: x


def add_text_columns(df):
    title = df["title"].fillna("").str.replace(
        r"\s*[-|–]\s*(Báo\s+)?(VnExpress|Dân trí|Tuổi Trẻ|Tuoi Tre).*$", "", regex=True, case=False)
    full = title + ". " + df["content"].fillna("")
    df["text_clean"] = [clean_text(t) for t in tqdm(full, desc="clean")]
    df["text_seg"] = [segment_text(t) for t in tqdm(full, desc="tách từ")]
    df["text"] = df["text_seg"].map(remove_stopwords)  # tách từ + bỏ stopword
    return df


def main():
    df = pd.read_csv(DATASET_CSV)
    train, test = train_test_split(df, test_size=TEST_SIZE, stratify=df["label"],
                                   random_state=RANDOM_STATE)
    for name, part, path in (("train", train, TRAIN_CSV), ("test", test, TEST_CSV)):
        part = add_text_columns(part.copy())
        part.to_csv(path, index=False, encoding="utf-8-sig")
        print(name, len(part))


if __name__ == "__main__":
    main()
