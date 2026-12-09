"""Find related recent articles from configured publishers, without local datasets.

Không phụ thuộc streamlit: có bộ nhớ đệm riêng (10 phút) và KHÔNG lưu đệm khi tải RSS thất bại,
nên một lần timeout không làm mất nguồn đó trong 10 phút.
"""
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlparse

import feedparser
import requests
from bs4 import BeautifulSoup
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from config import FEEDS, USER_AGENT
from preprocess import normalize, strip_symbols

CACHE_SECONDS = 600
_cache = {}   # {(nguồn, url RSS): (thời điểm, danh sách bài)}


def _candidates(item):
    source, url = item
    hit = _cache.get(item)
    if hit and time.time() - hit[0] < CACHE_SECONDS:
        return hit[1]
    try:
        response = requests.get(url, timeout=(5, 8), headers={"User-Agent": USER_AGENT})
        response.raise_for_status()
        entries = feedparser.parse(response.content).entries
        result = [dict(source=source, url=entry.link,
                       title=BeautifulSoup(entry.get("title", ""), "html.parser").get_text(" ", strip=True),
                       content=BeautifulSoup(entry.get("summary", ""), "html.parser").get_text(" ", strip=True))
                  for entry in entries[:30]
                  if entry.get("link") and urlparse(entry.link).scheme in ("http", "https")]
    except requests.RequestException:
        return []                      # lỗi mạng: không lưu đệm
    if result:
        _cache[item] = (time.time(), result)
    return result


def recommend_articles(text, label, limit=5, exclude_url=""):
    feeds = [(source, url) for source, categories in FEEDS.items()
             for url in categories.get(label, [])]
    with ThreadPoolExecutor(max_workers=3) as pool:
        links = [item for group in pool.map(_candidates, feeds) for item in group]
    articles = list({a["url"]: a for a in links}.values())
    articles = list({a["title"].strip().lower(): a for a in articles}.values())
    if exclude_url:                    # không gợi ý lại chính bài người dùng đang xem
        articles = [a for a in articles if a["url"] != exclude_url]
    if not articles:
        return []
    documents = [strip_symbols(normalize(text))] + [
        strip_symbols(normalize(a["title"] + ". " + a["content"])) for a in articles]
    try:
        matrix = TfidfVectorizer(ngram_range=(1, 2)).fit_transform(documents)
    except ValueError:
        return []
    scores = cosine_similarity(matrix[:1], matrix[1:]).ravel()
    ranked = []
    for i in scores.argsort()[::-1]:
        if 0.03 <= scores[i] < 0.9999:
            ranked.append(dict(articles[i], score=float(scores[i])))
    # Prefer different publishers, then fill remaining places by similarity.
    selected, sources = [], set()
    for article in ranked:
        if article["source"] not in sources:
            selected.append(article)
            sources.add(article["source"])
        if len(selected) == limit:
            break
    for article in ranked:
        if len(selected) >= limit:
            break
        if article not in selected:
            selected.append(article)
    return selected
