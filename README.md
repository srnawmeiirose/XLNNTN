# Hệ thống phân loại tin tức tiếng Việt tự động

Phân loại bài báo tiếng Việt vào 5 chủ đề: **Thể thao, Giáo dục, Kinh tế, Công nghệ, Giải trí**.
Hướng tiếp cận: học máy truyền thống + xử lý ngôn ngữ tự nhiên. Biểu diễn văn bản bằng **TF-IDF**
(unigram + bigram), huấn luyện và so sánh 3 thuật toán: **Naive Bayes**, **Logistic Regression**, **SVM (LinearSVC)**.
Không cần GPU. Ngoài phân loại, ứng dụng demo còn **tóm tắt bài báo**, **gợi ý bài tương tự trong kho dữ liệu**
và **gợi ý bài tương tự mới nhất trên web**.

```
Thu thập dữ liệu → Làm sạch/gán nhãn → Chia 80/20 → Tách từ + bỏ stopword → TF-IDF
→ Huấn luyện 3 mô hình → Đánh giá, so sánh → Demo (dán nội dung hoặc nhập link bài báo)
```

## 1. Kết quả chính (tập kiểm thử 937 bài, 5 nhóm cân bằng)

| Mô hình | CV F1 macro (5-fold) | Accuracy | F1 macro | Huấn luyện* |
|---|---|---|---|---|
| Naive Bayes | 0,943 ± 0,011 | 0,942 | 0,942 | ~0,02 s |
| Logistic Regression | 0,963 ± 0,003 | 0,950 | 0,950 | ~1,3 s |
| **SVM (LinearSVC)** | **0,969 ± 0,003** | **0,953** | **0,953** | ~0,26 s |

\* Chỉ tính bộ phân loại; bước TF-IDF dùng chung mất khoảng 5 s. Thời gian thay đổi theo máy và giữa các lần chạy;
số liệu mới nhất của lần chạy hiện tại nằm trong `results/metrics.json`.

- Đánh giá chéo nguồn (huấn luyện trên 2 báo, kiểm thử trên báo còn lại): F1 macro khoảng 0,92 – 0,93.
- Cặp chủ đề hay nhầm nhất: **Kinh tế ↔ Công nghệ**.
- Chi tiết các bảng và hình nằm trong thư mục `results/`.

## 2. Cấu trúc thư mục

```
├── app.py                    # Giao diện demo (Streamlit)
├── pipeline.ipynb            # Notebook chạy quy trình và xem kết quả
├── requirements.txt          # Thư viện cần cài (không ghi phiên bản)
├── requirements_da_chay.txt  # Danh sách thư viện kèm phiên bản đã dùng để chạy (pip freeze)
├── .gitignore
├── src/
│   ├── config.py             # Đường dẫn, danh sách nhãn, RSS, CSS selector, độ trễ khi thu thập
│   ├── crawl.py              # Thu thập qua RSS (ít bài, dùng để lấy bài mới)
│   ├── crawl_archive.py      # Thu thập nhanh qua các trang phân trang của chuyên mục (dùng chính)
│   ├── clean_merge.py        # Hợp nhất, loại bài trùng/ngắn/đa chuyên mục, cân bằng các nhóm
│   ├── preprocess.py         # Làm sạch, chuẩn hóa NFC, tách từ (Underthesea), bỏ stopword
│   ├── prepare.py            # Chia train/test 80/20 có phân tầng + tiền xử lý
│   ├── train.py              # TF-IDF + 3 mô hình, GridSearchCV 5-fold, đánh giá, lưu mô hình
│   ├── experiments.py        # Khảo sát tiền xử lý + đánh giá chéo nguồn
│   ├── fetch_article.py      # Lấy nội dung bài báo từ link (cho demo)
│   ├── summarizer.py         # Tóm tắt trích xuất (TextRank)
│   ├── kho.py                # Kho bài báo: dataset.csv + user_articles.csv, tìm bài tương tự
│   └── web_recommender.py    # Gợi ý bài tương tự mới nhất từ RSS của các báo
├── data/
│   ├── raw/                  # Bài thu thập được theo từng báo (vnexpress.csv, dantri.csv, tuoitre.csv)
│   ├── processed/            # dataset.csv, train.csv, test.csv
│   ├── stopwords_vi.txt      # Danh sách stopword tiếng Việt
│   └── user_articles.csv     # (tự tạo khi dùng demo) bài do người dùng nhập / gợi ý từ web, KHÔNG dùng để huấn luyện
├── models/best_model.joblib
└── results/                  # metrics.json, biểu đồ, ma trận nhầm lẫn, ablation.csv, cross_source.csv, ...
```

Dữ liệu CSV có các cột: `title, content, label, source, url`.

## 3. Cài đặt

Yêu cầu: **Python 3.10** (đã kiểm tra với 3.10.22) và kết nối Internet (cài thư viện, thu thập dữ liệu, gợi ý bài trên web,
lần đầu chạy Underthesea có thể tải thêm mô hình).

### Cách A: Anaconda (khuyên dùng)

Mở **Anaconda Prompt**:
```
conda create -n xlnntn python=3.10 -y
conda activate xlnntn
cd /d <đường dẫn tới thư mục dự án>
pip install -r requirements.txt
```
Nếu `requirements.txt` gây lỗi xung đột phiên bản, dùng danh sách đã chạy được: `pip install -r requirements_da_chay.txt`.

### Cách B: venv
```
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

### Dùng trong VS Code
1. Mở thư mục dự án bằng **File → Open Folder**; cài extension **Python** và **Jupyter**.
2. **Ctrl+Shift+P → Python: Select Interpreter** và chọn môi trường vừa tạo (`xlnntn` hoặc `.venv`).
3. Mở **Terminal → New Terminal**; đầu dòng lệnh phải có tên môi trường, ví dụ `(xlnntn)`.

**Gặp lỗi thường gặp trên Windows PowerShell:**
- *"running scripts is disabled"*: chạy `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, rồi mở terminal mới.
- *`conda` không được nhận ra*: chạy lần lượt (thay đường dẫn Anaconda của bạn) rồi kích hoạt môi trường:
  ```
  & D:\anaconda3\shell\condabin\conda-hook.ps1
  conda activate xlnntn
  ```
  Hoặc gọi thẳng Python của môi trường: `D:\anaconda3\envs\xlnntn\python.exe src/train.py`.
- Gõ từng dòng một và **không gõ ký hiệu `>>`** (đó chỉ là dấu nhắc của PowerShell).

## 4. Chạy nhanh (dùng dữ liệu có sẵn, không cần thu thập lại)

Nếu thư mục `data/processed/` đã có `train.csv` và `test.csv`, chạy từ thư mục gốc:
```
python src/train.py                 # huấn luyện + so sánh (vài phút), tạo lại models/ và results/
python src/experiments.py           # khảo sát tiền xử lý + chéo nguồn (vài phút)
streamlit run app.py                # mở demo tại http://localhost:8501
```
Nên chạy lại `train.py` trên máy của bạn để mô hình `best_model.joblib` tương thích phiên bản scikit-learn đang cài.

## 5. Chạy toàn bộ quy trình từ đầu

Chạy trong terminal, từ **thư mục gốc** của dự án, đúng thứ tự:

**Bước 1. Thu thập dữ liệu** (mỗi báo ở một terminal riêng để chạy song song; mỗi lệnh mất khoảng 1–2,5 giờ):
```
python src/crawl_archive.py --source vnexpress --per-label 400 --delay 1.5 3
python src/crawl_archive.py --source tuoitre   --per-label 400 --delay 1.5 3
python src/crawl_archive.py --source dantri    --per-label 400 --delay 3 5
```
- Thử nhỏ trước: `python src/crawl_archive.py --source vnexpress --per-label 5 --pages 2`
- Dữ liệu được lưu mỗi 25 bài vào `data/raw/<báo>.csv`; chạy lại sẽ bỏ qua URL đã có (có thể dừng bằng Ctrl+C rồi chạy tiếp).
- `python src/crawl.py` (RSS) chỉ lấy khoảng vài chục bài mới mỗi chuyên mục; dùng để bổ sung, **không chạy đồng thời** với `crawl_archive.py` cho cùng một báo.
- Dân trí có thể tạm chặn nếu truy cập quá nhanh; tăng `--delay` hoặc chờ vài giờ nếu gặp lỗi timeout.
- Tuổi Trẻ chỉ phân trang được khoảng 2–3 trang nên có ít bài hơn (~350).
- Nếu báo đổi giao diện: sửa RSS/CSS selector trong `src/config.py` và mẫu phân trang trong `src/crawl_archive.py`.
- Tuân thủ `robots.txt`, đặt độ trễ giữa các lần truy cập; dữ liệu chỉ dùng cho mục đích học tập.

**Bước 2. Hợp nhất, làm sạch và cân bằng:**
```
python src/clean_merge.py --max-per-class 2000
```
Xem bảng đếm in ra, tìm nhóm có **ít bài nhất** (ví dụ 937), rồi chạy lại với đúng số đó để các nhóm bằng nhau:
```
python src/clean_merge.py --max-per-class 937
```

**Bước 3. Chia tập và tiền xử lý** (tách từ khá chậm, khoảng 3–5 phút cho ~4.700 bài):
```
python src/prepare.py
```

**Bước 4. Huấn luyện và so sánh 3 mô hình:**
```
python src/train.py
```

**Bước 5. Thí nghiệm** (khảo sát tiền xử lý + đánh giá chéo nguồn):
```
python src/experiments.py
```
Tùy chọn: để kiểm thử thêm trên một bộ dữ liệu công khai, tạo thư mục `data/external/` và đặt vào đó file CSV
có cột `content` và `label` (nhãn thuộc 5 nhóm trên); `experiments.py` sẽ tự dùng làm tập kiểm thử độc lập.

**Bước 6. Demo web:**
```
streamlit run app.py
```
Nếu Streamlit hỏi email, nhấn Enter để bỏ qua. Dừng bằng Ctrl+C.

## 6. Chạy bằng notebook

Mở `pipeline.ipynb`, chọn kernel `xlnntn` (góc trên bên phải) và chạy **từng ô** từ trên xuống (Shift+Enter):

| Mục | Nội dung |
|---|---|
| 0 | Cài đặt đường dẫn (chạy đầu tiên) |
| 1 | Dữ liệu thô: thu thập làm bằng terminal (Bước 1), notebook chỉ đọc và thống kê `data/raw/`. **Không chạy ô thu thập nào nếu còn trong notebook** |
| 2 | Hợp nhất và làm sạch (`clean_merge.py`) |
| 3 | Chia tập và tiền xử lý (`prepare.py`) |
| 4 | Huấn luyện và so sánh 3 mô hình, ma trận nhầm lẫn, đo thời gian |
| 5 | Thí nghiệm (`experiments.py`) |
| 6 | Phân tích lỗi |
| 7 | Demo: dán nội dung bài hoặc nhập link |

Nếu sửa file `.py` trong `src/`, hãy bấm **Restart** kernel trước khi chạy lại.

## 7. Demo (Streamlit)

`streamlit run app.py` → tab **Phân tích & Dự đoán** có hai cách nhập: **nhập link bài báo** hoặc **dán nội dung**.
Với mỗi bài, ứng dụng hiển thị:

1. **Chủ đề dự đoán** và độ tin cậy (kèm biểu đồ xác suất từng nhóm; cảnh báo khi độ tin cậy dưới 60%).
2. **Tóm tắt** 3 câu bằng TextRank trích xuất (`src/summarizer.py`).
3. **Bài tương tự trong kho dữ liệu**: TF-IDF + cosine trên `dataset.csv` và `user_articles.csv` (`src/kho.py`).
4. **Bài tương tự mới nhất trên web**: lấy RSS chuyên mục của nhóm được dự đoán từ VnExpress, Dân trí, Tuổi Trẻ rồi xếp hạng theo
   độ giống tiêu đề + mô tả (`src/web_recommender.py`).

Tab **Đánh giá Mô hình** hiển thị bảng so sánh và ma trận nhầm lẫn.

Lưu ý:
- Nhập link hoạt động tốt nhất với VnExpress, Dân trí, Tuổi Trẻ; trang khác thử trích xuất chung, có thể không đúng;
  bài cần đăng nhập hoặc tải bằng JavaScript sẽ không lấy được.
- Mỗi lần phân tích, bài người dùng nhập (và các bài gợi ý từ web) được lưu vào `data/user_articles.csv` với nhãn do mô hình **dự đoán**.
  File này chỉ phục vụ gợi ý/tóm tắt và **không được dùng để huấn luyện**. Xóa file này để làm trống kho người dùng.
- Mô hình chỉ biết 5 chủ đề: tin ngoài các chủ đề này (thời sự, đối ngoại...) vẫn bị xếp vào một nhóm, đôi khi với xác suất cao.

## 8. Thiết kế đánh giá (tránh rò rỉ dữ liệu)

- Chia train/test 80/20 có phân tầng, cố định `random_state=42`, **trước** khi trích xuất đặc trưng; tập kiểm thử chỉ dùng để đánh giá cuối.
- TF-IDF nằm trong `Pipeline` nên được fit lại trong từng fold; siêu tham số chọn bằng GridSearchCV 5-fold theo F1 macro trên tập huấn luyện.
- Mô hình tốt nhất được chọn theo điểm CV (không nhìn tập kiểm thử). Nếu là SVM, mô hình cho demo được bọc `CalibratedClassifierCV` để có xác suất.
- Khảo sát tiền xử lý dùng CV trên tập huấn luyện; mỗi lần chỉ đổi một yếu tố.

## 9. Hạn chế

- Nhãn lấy theo chuyên mục của tòa soạn nên có bài nằm ở ranh giới (đặc biệt Kinh tế ↔ Công nghệ).
- Bài toán 5 lớp đóng: tin ngoài 5 chủ đề vẫn bị xếp vào một nhóm; hướng cải thiện là thêm lớp "Khác" hoặc đặt ngưỡng từ chối dự đoán.
- Dữ liệu từ 3 báo thu thập trong cùng một giai đoạn; Tuổi Trẻ có ít bài hơn hai báo còn lại.
- Siêu tham số tối ưu của Naive Bayes, Logistic Regression và SVM nằm ở biên lưới tìm kiếm; có thể mở rộng lưới.
- Tóm tắt (TextRank) và gợi ý bài (TF-IDF + cosine) chưa được đánh giá định lượng, chỉ minh họa trong demo. Tóm tắt là trích xuất câu, không viết lại;
  gợi ý trên web chỉ dựa vào tiêu đề và mô tả RSS của các bài mới nhất.
- Hướng mở rộng: thử fine-tune PhoBERT (cần GPU) và so sánh trên cùng tập kiểm thử.

## 10. Lưu ý sử dụng dữ liệu

Nội dung bài báo thuộc về các tòa soạn VnExpress, Dân trí, Tuổi Trẻ. Dữ liệu chỉ phục vụ học tập và nghiên cứu,
**không đăng công khai** bộ dữ liệu này (không đưa `data/` lên kho mã nguồn công khai).
