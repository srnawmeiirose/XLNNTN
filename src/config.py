from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
RAW_DIR = BASE / "data" / "raw"
PROC_DIR = BASE / "data" / "processed"
EXT_DIR = BASE / "data" / "external"
MODEL_DIR = BASE / "models"
RESULT_DIR = BASE / "results"
STOPWORDS_FILE = BASE / "data" / "stopwords_vi.txt"

DATASET_CSV = PROC_DIR / "dataset.csv"      # sau khi hợp nhất + làm sạch
TRAIN_CSV = PROC_DIR / "train.csv"
TEST_CSV = PROC_DIR / "test.csv"

LABELS = ["Thể thao", "Giáo dục", "Kinh tế", "Công nghệ", "Giải trí"]
RANDOM_STATE = 42
TEST_SIZE = 0.2

# Bảng ánh xạ chuyên mục -> nhãn (RSS). KIỂM TRA LẠI URL trên trình duyệt trước khi chạy,
# vì các báo có thể đổi đường dẫn RSS. Mở https://<báo>/rss để xem danh sách hiện tại.
FEEDS = {
    "vnexpress": {
        "Thể thao": ["https://vnexpress.net/rss/the-thao.rss"],
        "Giáo dục": ["https://vnexpress.net/rss/giao-duc.rss"],
        "Kinh tế": ["https://vnexpress.net/rss/kinh-doanh.rss"],
        "Công nghệ": ["https://vnexpress.net/rss/so-hoa.rss"],
        "Giải trí": ["https://vnexpress.net/rss/giai-tri.rss"],
    },
    "dantri": {
        "Thể thao": ["https://dantri.com.vn/rss/the-thao.rss"],
        "Giáo dục": ["https://dantri.com.vn/rss/giao-duc.rss"],
        "Kinh tế": ["https://dantri.com.vn/rss/kinh-doanh.rss"],
        "Công nghệ": ["https://dantri.com.vn/rss/cong-nghe.rss"],
        "Giải trí": ["https://dantri.com.vn/rss/giai-tri.rss"],
    },
    "tuoitre": {
        "Thể thao": ["https://tuoitre.vn/rss/the-thao.rss"],
        "Giáo dục": ["https://tuoitre.vn/rss/giao-duc.rss"],
        "Kinh tế": ["https://tuoitre.vn/rss/kinh-doanh.rss"],
        "Công nghệ": ["https://tuoitre.vn/rss/nhip-song-so.rss"],
        "Giải trí": ["https://tuoitre.vn/rss/giai-tri.rss"],
    },
}

# CSS selector chứa nội dung bài (thử lần lượt). Nếu báo đổi giao diện, sửa tại đây.
CONTENT_SELECTORS = {
    "vnexpress": ["article.fck_detail p", "p.Normal"],
    "dantri": ["div.singular-content p", "div.detail-content p", "article p"],
    "tuoitre": ["div.detail-content p", "div[data-role='content'] p", "article p"],
}
MIN_CHARS = 300          # bài ngắn hơn bị loại
REQUEST_DELAY = (3.0, 6.0)  # giây, độ trễ ngẫu nhiên giữa các request
USER_AGENT = "Mozilla/5.0 (student project; contact: your-email@example.com)"
