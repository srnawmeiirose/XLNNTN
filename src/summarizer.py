"""Tóm tắt bài báo tự động (trích xuất): chọn vài câu quan trọng nhất, giữ nguyên thứ tự gốc.

Cách làm (TextRank đơn giản):
  1. Tách bài thành câu.
  2. Biểu diễn mỗi câu bằng vector TF-IDF.
  3. Tính độ giống nhau (cosine) giữa các câu -> đồ thị câu.
  4. Chạy PageRank trên đồ thị: câu nào giống nhiều câu khác (nói về ý chính) thì điểm cao.
  5. Lấy n câu điểm cao nhất, xếp lại theo thứ tự xuất hiện trong bài.

Dùng thử: python src/summarizer.py   (đọc văn bản từ stdin)
"""
import re
import sys

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from preprocess import clean_text

# Tách câu: sau dấu . ! ? ( kèm dấu đóng ngoặc/nháy ) và khoảng trắng, câu sau bắt đầu bằng chữ hoa/số/nháy
_SENT_SPLIT = re.compile(r'(?<=[.!?…])["”’)\]]*\s+(?=["“‘(\[]?[A-ZÀ-Ỹ0-9])')
MIN_WORDS = 6      # câu ngắn hơn bị bỏ (chú thích ảnh, tiêu đề phụ...)
MAX_WORDS = 80     # câu quá dài thường là đoạn dán dính nhau


_END_PUNCT = (".", "!", "?", "…", ":", '"', "”", ")", ";")
_GLUED = re.compile(r"([a-zà-ỹ][.!?…])(?=[A-ZÀ-Ỹ])")   # "sáp nhập.Tại" -> "sáp nhập. Tại"


def _is_heading(line):
    """Dòng ngắn, không kết thúc bằng dấu câu = tiêu đề phụ của đoạn."""
    return len(line.split()) <= 15 and not line.endswith(_END_PUNCT)


def split_sentences(text):
    """Tách câu. Văn bản dán từ trang web thường có nhiều dòng (đoạn + tiêu đề phụ):
    mỗi dòng xử lý riêng, bỏ tiêu đề phụ, và sửa chỗ thiếu dấu cách sau dấu chấm."""
    lines = [re.sub(r"\s+", " ", l).strip() for l in str(text).replace("\r", "\n").split("\n")]
    lines = [l for l in lines if l]
    if not lines:
        return []
    kept = [l for l in lines if not _is_heading(l)] if len(lines) > 1 else lines
    kept = kept or lines
    sentences = []
    for line in kept:
        line = _GLUED.sub(r"\1 ", line)
        sentences += [s.strip() for s in _SENT_SPLIT.split(line) if s.strip()]
    return sentences


def _pagerank(sim, damping=0.85, iters=60, tol=1e-6):
    n = sim.shape[0]
    row_sum = sim.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1.0
    trans = sim / row_sum
    rank = np.full(n, 1.0 / n)
    for _ in range(iters):
        new = (1 - damping) / n + damping * trans.T @ rank
        if np.abs(new - rank).sum() < tol:
            rank = new
            break
        rank = new
    return rank


def summarize(text, n_sentences=3, title=""):
    """Trả về bản tóm tắt (chuỗi) gồm tối đa n_sentences câu quan trọng nhất."""
    sentences = split_sentences(text)
    # Chỉ xét câu có độ dài hợp lý
    candidates = [(i, s) for i, s in enumerate(sentences) if MIN_WORDS <= len(s.split()) <= MAX_WORDS]
    if not candidates:
        return " ".join(sentences[:n_sentences])
    if len(candidates) <= n_sentences:
        return " ".join(s for _, s in candidates)

    cleaned = [clean_text(s) for _, s in candidates]
    try:
        matrix = TfidfVectorizer(sublinear_tf=True).fit_transform(cleaned)
    except ValueError:  # toàn câu rỗng sau khi làm sạch
        return " ".join(s for _, s in candidates[:n_sentences])

    sim = cosine_similarity(matrix)
    np.fill_diagonal(sim, 0.0)
    score = _pagerank(sim)

    # Câu giống tiêu đề thường là ý chính; câu đầu bài (sapo) thường tóm cả bài -> cộng nhẹ.
    if title.strip():
        try:
            tv = TfidfVectorizer(sublinear_tf=True).fit(cleaned + [clean_text(title)])
            score = score + score.mean() * cosine_similarity(
                tv.transform([clean_text(title)]), tv.transform(cleaned)).ravel()
        except ValueError:
            pass
    position_bonus = np.linspace(1.0, 0.0, len(candidates)) * score.mean() * 0.5
    score = score + position_bonus

    top = sorted(np.argsort(score)[::-1][:n_sentences])   # giữ thứ tự gốc
    return " ".join(candidates[i][1] for i in top)


if __name__ == "__main__":
    print(summarize(sys.stdin.read()))