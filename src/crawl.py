"""Bước 1a: thu thập bài viết từ RSS của VnExpress, Dân trí, Tuổi Trẻ.
Chạy:  python src/crawl.py                (tất cả)
       python src/crawl.py --sources vnexpress --limit 50
Có thể chạy lại nhiều ngày: URL đã có sẽ được bỏ qua, dữ liệu cộng dồn.
"""
import argparse, random, time
from urllib import robotparser
from urllib.parse import urlparse

import pandas as pd
import requests
from bs4 import BeautifulSoup

from config import *

try:
    from tqdm import tqdm
except ImportError:
    tqdm = lambda x, **k: x

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": USER_AGENT})
_robots = {}


def allowed(url):
    host = "{0.scheme}://{0.netloc}".format(urlparse(url))
    if host not in _robots:
        rp = robotparser.RobotFileParser()
        try:
            rp.set_url(host + "/robots.txt"); rp.read()
        except Exception:
            rp = None
        _robots[host] = rp
    rp = _robots[host]
    return True if rp is None else rp.can_fetch(USER_AGENT, url)


def get(url):
    if not allowed(url):
        return None
    time.sleep(random.uniform(*REQUEST_DELAY))
    try:
        r = SESSION.get(url, timeout=20)
        r.raise_for_status()
        r.encoding = r.apparent_encoding if not r.encoding else r.encoding
        return r.text
    except Exception as e:
        print("  ! lỗi", url, e)
        return None


def feed_links(feed_url):
    xml = get(feed_url)
    if not xml:
        return []
    soup = BeautifulSoup(xml, "xml")
    return [i.find("link").get_text(strip=True) for i in soup.find_all("item") if i.find("link")]


def parse_article(source, html):
    soup = BeautifulSoup(html, "lxml")
    title = ""
    og = soup.find("meta", property="og:title")
    if og and og.get("content"):
        title = og["content"].strip()
    elif soup.find("h1"):
        title = soup.find("h1").get_text(" ", strip=True)
    paras = []
    for sel in CONTENT_SELECTORS[source] + ["article p"]:
        found = soup.select(sel)
        if len(found) >= 3:
            paras = [p.get_text(" ", strip=True) for p in found]
            break
    content = " ".join(p for p in paras if p)
    return title, content


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="*", default=list(FEEDS))
    ap.add_argument("--limit", type=int, default=None, help="số bài tối đa mỗi (nguồn, nhãn)")
    args = ap.parse_args()
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    for source in args.sources:
        out = RAW_DIR / f"{source}.csv"
        old = pd.read_csv(out) if out.exists() else pd.DataFrame(
            columns=["title", "content", "label", "source", "url"])
        seen = set(old["url"])
        rows = []
        for label, feeds in FEEDS[source].items():
            links = []
            for f in feeds:
                links += feed_links(f)
            links = [u for u in dict.fromkeys(links) if u not in seen]
            if args.limit:
                links = links[: args.limit]
            print(f"[{source}] {label}: {len(links)} bài mới")
            for url in tqdm(links):
                html = get(url)
                if not html:
                    continue
                title, content = parse_article(source, html)
                if len(content) >= MIN_CHARS:
                    rows.append(dict(title=title, content=content, label=label, source=source, url=url))
        if rows:
            df = pd.concat([old, pd.DataFrame(rows)], ignore_index=True)
            df.to_csv(out, index=False, encoding="utf-8-sig")
        print(f"[{source}] tổng cộng {len(old) + len(rows)} bài -> {out}")


if __name__ == "__main__":
    main()
