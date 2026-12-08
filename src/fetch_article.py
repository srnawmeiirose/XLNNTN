"""Lấy tiêu đề + nội dung bài báo từ một đường link (dùng cho demo).
- VnExpress, Dân trí, Tuổi Trẻ: dùng đúng bộ chọn nội dung (CSS selector) trong config.py.
- Báo/trang khác: thử cách trích xuất chung (thẻ <article>, các đoạn <p> dài). Không đảm bảo luôn đúng.
"""
import re
from urllib.parse import urlparse

from bs4 import BeautifulSoup

import crawl
from config import CONTENT_SELECTORS

SITE_SUFFIX = re.compile(r"\s*[-|–]\s*(Báo\s+)?(VnExpress|Dân trí|Tuổi Trẻ|Tuoi Tre).*$", re.I)
HOSTS = {"vnexpress.net": "vnexpress", "dantri.com.vn": "dantri", "tuoitre.vn": "tuoitre"}
MIN_CHARS_DEMO = 200


def detect_source(url):
    host = urlparse(url).netloc.lower()
    for h, s in HOSTS.items():
        if host == h or host.endswith("." + h):
            return s
    return None


def _generic_extract(html):
    soup = BeautifulSoup(html, "lxml")
    for t in soup(["script", "style", "noscript", "header", "footer", "nav", "aside", "form"]):
        t.decompose()
    og = soup.find("meta", property="og:title")
    if og and og.get("content"):
        title = og["content"].strip()
    elif soup.find("h1"):
        title = soup.find("h1").get_text(" ", strip=True)
    else:
        title = soup.title.get_text(strip=True) if soup.title else ""
    paras = soup.select("article p")
    if len(paras) < 3:
        paras = soup.find_all("p")
    texts = [p.get_text(" ", strip=True) for p in paras]
    content = " ".join(t for t in texts if len(t) > 40)
    return title, content


def fetch_article(url):
    """Trả về (tiêu đề, nội dung). Ném ValueError kèm thông báo tiếng Việt nếu thất bại."""
    url = url.strip()
    if not url:
        raise ValueError("Bạn chưa nhập đường link.")
    if not re.match(r"^https?://", url):
        url = "https://" + url
    html = crawl.get(url)
    if not html:
        raise ValueError("Không tải được trang (lỗi mạng, trang chặn truy cập tự động, hoặc robots.txt không cho phép). "
                         "Hãy thử link khác hoặc dùng cách dán nội dung.")
    title, content = "", ""
    source = detect_source(url)
    if source:
        title, content = crawl.parse_article(source, html)
    if len(content) < MIN_CHARS_DEMO:
        title2, content2 = _generic_extract(html)
        if len(content2) > len(content):
            title, content = title or title2, content2
    if len(content) < MIN_CHARS_DEMO:
        raise ValueError("Không trích xuất được nội dung bài (trang có thể cần đăng nhập, bị chặn đọc, hoặc nội dung tải bằng JavaScript). "
                         "Hãy dùng cách dán nội dung.")
    return SITE_SUFFIX.sub("", title).strip(), content
