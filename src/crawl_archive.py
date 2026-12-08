"""Thu thập NHANH: duyệt các trang phân trang của chuyên mục (trang 1, 2, 3, ...) để lấy bài cũ.
Dùng khi RSS không đủ số lượng. Cộng dồn vào data/raw/<nguồn>.csv (bỏ qua URL đã có).

Ví dụ (mỗi lệnh chạy ở một terminal riêng, 3 báo chạy song song vì khác máy chủ):
  python src/crawl_archive.py --source vnexpress --per-label 400 --delay 1.5 3
  python src/crawl_archive.py --source tuoitre   --per-label 400 --delay 1.5 3
  python src/crawl_archive.py --source dantri    --per-label 400 --delay 3 5
Thử nhỏ trước:  python src/crawl_archive.py --source vnexpress --per-label 5 --pages 2
"""
import argparse, re
from urllib.parse import urljoin, urlparse

import pandas as pd
from bs4 import BeautifulSoup

import crawl                      # dùng lại get() và parse_article()
from config import *

# (mẫu URL trang 1, mẫu URL trang n). Nếu một báo đổi cách phân trang, sửa ở đây:
# mở chuyên mục trên trình duyệt, bấm sang trang 2 và xem địa chỉ trên thanh URL.
CATEGORIES = {
    "vnexpress": {
        "Thể thao": ("https://vnexpress.net/the-thao", "https://vnexpress.net/the-thao-p{n}"),
        "Giáo dục": ("https://vnexpress.net/giao-duc", "https://vnexpress.net/giao-duc-p{n}"),
        "Kinh tế": ("https://vnexpress.net/kinh-doanh", "https://vnexpress.net/kinh-doanh-p{n}"),
        "Công nghệ": ("https://vnexpress.net/so-hoa", "https://vnexpress.net/so-hoa-p{n}"),
        "Giải trí": ("https://vnexpress.net/giai-tri", "https://vnexpress.net/giai-tri-p{n}"),
    },
    "dantri": {
        "Thể thao": ("https://dantri.com.vn/the-thao.htm", "https://dantri.com.vn/the-thao/trang-{n}.htm"),
        "Giáo dục": ("https://dantri.com.vn/giao-duc.htm", "https://dantri.com.vn/giao-duc/trang-{n}.htm"),
        "Kinh tế": ("https://dantri.com.vn/kinh-doanh.htm", "https://dantri.com.vn/kinh-doanh/trang-{n}.htm"),
        "Công nghệ": ("https://dantri.com.vn/cong-nghe.htm", "https://dantri.com.vn/cong-nghe/trang-{n}.htm"),
        "Giải trí": ("https://dantri.com.vn/giai-tri.htm", "https://dantri.com.vn/giai-tri/trang-{n}.htm"),
    },
    # CHƯA XÁC MINH phân trang của Tuổi Trẻ: hãy kiểm tra trên trình duyệt (bấm "Xem thêm"/trang 2) và sửa mẫu nếu cần.
    "tuoitre": {
        "Thể thao": ("https://tuoitre.vn/the-thao.htm", "https://tuoitre.vn/the-thao/trang-{n}.htm"),
        "Giáo dục": ("https://tuoitre.vn/giao-duc.htm", "https://tuoitre.vn/giao-duc/trang-{n}.htm"),
        "Kinh tế": ("https://tuoitre.vn/kinh-doanh.htm", "https://tuoitre.vn/kinh-doanh/trang-{n}.htm"),
        "Công nghệ": ("https://tuoitre.vn/nhip-song-so.htm", "https://tuoitre.vn/nhip-song-so/trang-{n}.htm"),
        "Giải trí": ("https://tuoitre.vn/giai-tri.htm", "https://tuoitre.vn/giai-tri/trang-{n}.htm"),
    },
}

# URL bài viết có dạng "...-<id số>.html/.htm"
ARTICLE_RE = {
    "vnexpress": re.compile(r"-\d{6,}\.html$"),
    "dantri": re.compile(r"-\d{10,}\.htm$"),
    "tuoitre": re.compile(r"-\d{10,}\.htm$"),
}
HOSTS = {"vnexpress": "vnexpress.net", "dantri": "dantri.com.vn", "tuoitre": "tuoitre.vn"}
SAVE_EVERY = 25


def extract_links(source, page_url, html, category_slug=None):
    """Lấy link bài viết từ một trang danh sách chuyên mục."""
    soup = BeautifulSoup(html, "lxml")
    anchors = soup.select("article a[href]") or soup.select("a[href]")
    out = []
    for a in anchors:
        u = urljoin(page_url, a["href"]).split("#")[0].split("?")[0]
        p = urlparse(u)
        if not p.netloc.endswith(HOSTS[source]) or not ARTICLE_RE[source].search(p.path):
            continue
        # dantri/tuoitre: đường dẫn bài bắt đầu bằng slug chuyên mục -> loại tin lẫn từ chuyên mục khác (thanh bên)
        if category_slug and source == "dantri" and not p.path.startswith("/" + category_slug + "/"):
            continue
        out.append(u)
    return list(dict.fromkeys(out))


def save(path, old, rows):
    df = pd.concat([old, pd.DataFrame(rows)], ignore_index=True) if rows else old
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, choices=list(CATEGORIES))
    ap.add_argument("--per-label", type=int, default=400, help="số bài mới tối đa cho mỗi nhóm")
    ap.add_argument("--pages", type=int, default=60, help="số trang danh sách tối đa mỗi chuyên mục")
    ap.add_argument("--delay", type=float, nargs=2, default=None, metavar=("MIN", "MAX"))
    args = ap.parse_args()
    if args.delay:
        crawl.REQUEST_DELAY = tuple(args.delay)

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    out = RAW_DIR / f"{args.source}.csv"
    old = pd.read_csv(out) if out.exists() else pd.DataFrame(columns=["title", "content", "label", "source", "url"])
    seen = set(old["url"])
    rows, since_save = [], 0

    for label, (first, nth) in CATEGORIES[args.source].items():
        slug = urlparse(first).path.strip("/").replace(".htm", "")
        got, empty_pages = 0, 0
        for n in range(1, args.pages + 1):
            if got >= args.per_label:
                break
            page_url = first if n == 1 else nth.format(n=n)
            html = crawl.get(page_url)
            if not html:
                empty_pages += 1
                if empty_pages >= 2:
                    break
                continue
            links = [u for u in extract_links(args.source, page_url, html, slug) if u not in seen]
            print(f"[{args.source}] {label} trang {n}: {len(links)} link mới")
            if not links:
                empty_pages += 1
                if empty_pages >= 2:     # 2 trang liên tiếp không có gì mới -> dừng chuyên mục này
                    break
                continue
            empty_pages = 0
            for u in links:
                if got >= args.per_label:
                    break
                art = crawl.get(u)
                seen.add(u)
                if not art:
                    continue
                title, content = crawl.parse_article(args.source, art)
                if len(content) >= MIN_CHARS:
                    rows.append(dict(title=title, content=content, label=label, source=args.source, url=u))
                    got += 1
                    since_save += 1
                    if since_save >= SAVE_EVERY:
                        old, rows, since_save = save(out, old, rows), [], 0
                        print(f"  (đã lưu) {label}: {got}/{args.per_label}")
        print(f"[{args.source}] {label}: thêm {got} bài")
        old, rows, since_save = save(out, old, rows), [], 0
    print(f"[{args.source}] XONG, tổng cộng {len(old)} bài -> {out}")


if __name__ == "__main__":
    main()
