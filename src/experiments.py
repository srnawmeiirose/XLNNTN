"""Bước 6 (thí nghiệm 2 và 3): khảo sát tiền xử lý & đánh giá chéo nguồn.
Chạy: python src/experiments.py
- Khảo sát tiền xử lý: CV 5-fold TRÊN TẬP HUẤN LUYỆN (không đụng tập kiểm thử).
- Chéo nguồn: huấn luyện trên 2 báo, kiểm thử trên báo còn lại (+ bộ dữ liệu công khai ở data/external/*.csv).
"""
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from config import *
from preprocess import remove_stopwords, preprocess_for_model
from train import make_tfidf


def model(ngram):
    return Pipeline([("tfidf", make_tfidf(ngram)), ("clf", LinearSVC(C=1.0))])


def ablation(train):
    # cấu hình gốc: tách từ + bỏ stopword + unigram+bigram; mỗi lần chỉ đổi một yếu tố
    configs = {
        "Gốc (tách từ, bỏ stopword, 1-2gram)": dict(seg=True, stop=True, ngram=(1, 2)),
        "Không tách từ": dict(seg=False, stop=True, ngram=(1, 2)),
        "Không bỏ stopword": dict(seg=True, stop=False, ngram=(1, 2)),
        "Chỉ unigram": dict(seg=True, stop=True, ngram=(1, 1)),
    }
    cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    for name, c in configs.items():
        X = train["text_seg" if c["seg"] else "text_clean"].fillna("")
        if c["stop"]:
            X = X.map(remove_stopwords)
        s = cross_val_score(model(c["ngram"]), X, train["label"], cv=cv, scoring="f1_macro", n_jobs=-1)
        rows.append(dict(cau_hinh=name, f1_macro=f"{s.mean():.4f} ± {s.std():.4f}", mean=s.mean()))
        print(rows[-1])
    return pd.DataFrame(rows)


def cross_source(all_df):
    rows = []
    for src in sorted(all_df["source"].unique()):
        tr, te = all_df[all_df["source"] != src], all_df[all_df["source"] == src]
        if te["label"].nunique() < 2 or tr["label"].nunique() < 2:
            continue
        m = model((1, 2)).fit(tr["text"].fillna(""), tr["label"])
        p = m.predict(te["text"].fillna(""))
        rows.append(dict(huan_luyen=" + ".join(sorted(set(tr["source"]))), kiem_thu=src, n_test=len(te),
                         accuracy=accuracy_score(te["label"], p), f1_macro=f1_score(te["label"], p, average="macro")))
        print(rows[-1])
    # bộ dữ liệu công khai (đã ánh xạ nhãn qua load_external.py), huấn luyện trên toàn bộ dữ liệu tự thu thập
    full = model((1, 2)).fit(all_df["text"].fillna(""), all_df["label"])
    for f in sorted(EXT_DIR.glob("*.csv")):
        ext = pd.read_csv(f).dropna(subset=["content"])
        ext = ext[ext["label"].isin(LABELS)]
        if ext.empty:
            continue
        p = full.predict(ext["content"].map(preprocess_for_model))
        rows.append(dict(huan_luyen="tất cả (tự thu thập)", kiem_thu=f.stem, n_test=len(ext),
                         accuracy=accuracy_score(ext["label"], p), f1_macro=f1_score(ext["label"], p, average="macro")))
        print(rows[-1])
    return pd.DataFrame(rows)


def main():
    RESULT_DIR.mkdir(exist_ok=True)
    train, test = pd.read_csv(TRAIN_CSV), pd.read_csv(TEST_CSV)
    ablation(train).to_csv(RESULT_DIR / "ablation.csv", index=False, encoding="utf-8-sig")
    cross_source(pd.concat([train, test], ignore_index=True)).to_csv(
        RESULT_DIR / "cross_source.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
