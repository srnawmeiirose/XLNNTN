"""Find related recent articles from configured publishers, without local datasets."""
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlparse

import feedparser
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from config import FEEDS, USER_AGENT
from bs4 import BeautifulSoup
import streamlit as st
from preprocess import normalize, strip_symbols


@st.cache_data(ttl=600, show_spinner=False, max_entries=30)
def _candidates(item):
    source, url = item
    try:
        response = requests.get(url, timeout=(2, 3), headers={"User-Agent": USER_AGENT})
        response.raise_for_status()
        entries = feedparser.parse(response.content).entries
        return [dict(source=source, url=entry.link,
                     title=BeautifulSoup(entry.get("title", ""), "html.parser").get_text(" ", strip=True),
                     content=BeautifulSoup(entry.get("summary", ""), "html.parser").get_text(" ", strip=True))
                for entry in entries[:30]
                if entry.get("link") and urlparse(entry.link).scheme in ("http", "https")]
    except requests.RequestException:
        return []


def recommend_articles(text, label, limit=5):
    feeds = [(source, url) for source, categories in FEEDS.items()
             for url in categories.get(label, [])]
    with ThreadPoolExecutor(max_workers=3) as pool:
        links = [item for group in pool.map(_candidates, feeds) for item in group]
    articles = list({a["url"]: a for a in links}.values())
    articles = list({a["title"].strip().lower(): a for a in articles}.values())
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

