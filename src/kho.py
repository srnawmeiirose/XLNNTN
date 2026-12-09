"""Kho bài báo: gộp dataset.csv (đã cào) với data/user_articles.csv (bài được thêm khi dùng app).

- similar_in_kho(): tìm bài tương tự đã có trong kho (TF-IDF + cosine).
- add_articles():   lưu bài mới vào data/user_articles.csv, bỏ qua bài trùng (theo URL hoặc nội dung).

Lưu ý: nhãn của bài trong user_articles.csv do mô hình DỰ ĐOÁN (cột label_source = "predicted"),
chưa có người kiểm tra -> KHÔNG đưa vào train.csv. Chỉ dùng cho gợi ý/tóm tắt.
"""
import hashlib
import re
import threading
from datetime import datetime

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from config import BASE, DATASET_CSV
from preprocess import clean_text

USER_CSV = BASE / "data" / "user_articles.csv"
COLUMNS = ["title", "content", "label", "source", "url"]
USER_COLUMNS = COLUMNS + ["label_source", "confidence", "content_type", "saved_at"]

_lock = threading.Lock()
_index = {"sig": None, "vectorizer": None, "matrix": None, "df": None}


def _key(text):
    return hashlib.md5(re.sub(r"\s+", " ", str(text).lower()).strip().encode()).hexdigest()


def _read_user():
    if not USER_CSV.exists():
        return pd.DataFrame(columns=USER_COLUMNS)
    return pd.read_csv(USER_CSV, encoding="utf-8-sig", keep_default_na=False)


def load_kho():
    """Gộp bài đã cào + bài người dùng thêm. Trả về DataFrame cột COLUMNS (+ cột phụ nếu có)."""
    base = pd.read_csv(DATASET_CSV, usecols=COLUMNS, encoding="utf-8-sig")
    base["origin"] = "dataset"
    user = _read_user()
    user["origin"] = "user"
    df = pd.concat([base, user], ignore_index=True)
    df = df.dropna(subset=["content"])
    df["title"] = df["title"].fillna("")
    return df.reset_index(drop=True)


def _signature():
    return tuple(p.stat().st_mtime_ns if p.exists() else 0 for p in (DATASET_CSV, USER_CSV))


def _build_index():
    """Dựng (hoặc dựng lại khi file đổi) chỉ mục TF-IDF của toàn bộ kho."""
    sig = _signature()
    if _index["sig"] == sig and _index["df"] is not None:
        return _index
    df = load_kho()
    docs = (df["title"] + ". " + df["content"]).map(clean_text)
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=100000, min_df=2, sublinear_tf=True)
    matrix = vec.fit_transform(docs)
    _index.update(sig=sig, vectorizer=vec, matrix=matrix, df=df)
    return _index


def size():
    return len(_build_index()["df"])


def similar_in_kho(text, exclude_url="", limit=5, min_score=0.05):
    """Các bài trong kho giống `text` nhất. Loại bài có cùng URL hoặc cùng nội dung với text."""
    with _lock:
        idx = _build_index()
    df, vec, matrix = idx["df"], idx["vectorizer"], idx["matrix"]
    query = vec.transform([clean_text(text)])
    scores = cosine_similarity(query, matrix).ravel()
    own_key = _key(text)
    out = []
    for i in scores.argsort()[::-1]:
        s = float(scores[i])
        if s < min_score:
            break
        row = df.iloc[i]
        if exclude_url and row["url"] == exclude_url:
            continue
        if s > 0.98 or _key(row["title"] + ". " + row["content"]) == own_key:
            continue   # chính bài đó
        out.append(dict(title=row["title"], content=row["content"], label=row["label"],
                        source=row["source"], url=row["url"], origin=row["origin"], score=s))
        if len(out) == limit:
            break
    return out


def add_articles(items):
    """Lưu danh sách bài vào kho người dùng. Mỗi item là dict gồm: title, content, label, source, url,
    và (tùy chọn) label_source, confidence, content_type. Trả về số bài mới thật sự được thêm."""
    with _lock:
        existing = load_kho()
        seen_urls = {u for u in existing["url"] if u}
        seen_keys = set((existing["title"] + ". " + existing["content"]).map(_key))
        rows = []
        for it in items:
            content = str(it.get("content", "")).strip()
            title = str(it.get("title", "")).strip()
            if not content:
                continue
            url = str(it.get("url", "") or "")
            k = _key(title + ". " + content)
            if (url and url in seen_urls) or k in seen_keys:
                continue
            seen_urls.add(url)
            seen_keys.add(k)
            rows.append(dict(
                title=title, content=content, label=it.get("label", ""),
                source=it.get("source", ""), url=url,
                label_source=it.get("label_source", "predicted"),
                confidence=round(float(it.get("confidence", 0.0)), 4),
                content_type=it.get("content_type", "full"),
                saved_at=datetime.now().isoformat(timespec="seconds")))
        if rows:
            new = pd.DataFrame(rows, columns=USER_COLUMNS)
            USER_CSV.parent.mkdir(parents=True, exist_ok=True)
            new.to_csv(USER_CSV, mode="a", index=False, encoding="utf-8-sig",
                       header=not USER_CSV.exists())
        return len(rows)
