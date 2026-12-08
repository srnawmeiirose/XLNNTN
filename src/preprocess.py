"""Bước 3: tiền xử lý văn bản tiếng Việt."""
import html, re, unicodedata
from config import STOPWORDS_FILE

try:
    from underthesea import word_tokenize
except ImportError:  # cho phép chạy thử khi chưa cài underthesea
    word_tokenize = None
    print("[cảnh báo] Chưa cài underthesea -> bỏ qua tách từ (chỉ tách theo âm tiết).")

_URL = re.compile(r"https?://\S+|www\.\S+")
_TAG = re.compile(r"<[^>]+>")
_SYMBOL = re.compile(r"[^\w\s]")
_DIGIT = re.compile(r"\d+")
_SPACE = re.compile(r"\s+")


def normalize(text):
    text = html.unescape(str(text))
    text = _TAG.sub(" ", text)
    text = _URL.sub(" ", text)
    text = unicodedata.normalize("NFC", text).lower()
    return text


def strip_symbols(text):
    text = _SYMBOL.sub(" ", text)      # giữ chữ cái tiếng Việt và dấu "_"
    text = _DIGIT.sub(" ", text)
    return _SPACE.sub(" ", text).strip()


def clean_text(text):
    """Không tách từ (tách theo âm tiết)."""
    return strip_symbols(normalize(text))


def segment_text(text):
    """Tách từ bằng Underthesea: 'học sinh' -> 'học_sinh'."""
    t = normalize(text)
    if word_tokenize is not None:
        t = word_tokenize(t, format="text")
    return strip_symbols(t)


_stop = None


def load_stopwords():
    global _stop
    if _stop is None:
        _stop = set()
        if STOPWORDS_FILE.exists():
            _stop = {w.strip().lower().replace(" ", "_") for w in
                     STOPWORDS_FILE.read_text(encoding="utf-8").splitlines() if w.strip()}
    return _stop


def remove_stopwords(text):
    sw = load_stopwords()
    return " ".join(w for w in text.split() if w not in sw)


def preprocess_for_model(text):
    """Quy trình dùng cho mô hình cuối (demo): làm sạch -> tách từ -> bỏ stopword."""
    return remove_stopwords(segment_text(text))
