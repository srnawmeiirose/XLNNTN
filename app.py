"""Demo web: streamlit run app.py
Hai cách nhập: dán nội dung bài báo, hoặc nhập link bài báo."""
import json
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import joblib
import pandas as pd
import streamlit as st
from config import MODEL_DIR, RESULT_DIR
from fetch_article import detect_source, fetch_article
import kho
from preprocess import preprocess_for_model
from summarizer import summarize
from web_recommender import recommend_articles

# 1. Cấu hình trang mở rộng (Wide layout)
st.set_page_config(
    page_title="Hệ thống Phân loại & Tóm tắt Tin tức",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# CSS tùy chỉnh để làm đẹp thẻ Tag và khoảng cách giao diện
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1200px;
    }
    .topic-badge {
        display: inline-block;
        padding: 0.4rem 1.2rem;
        font-size: 1.4rem;
        font-weight: 700;
        color: #ffffff;
        background: linear-gradient(135deg, #ff4b4b 0%, #ff7b54 100%);
        border-radius: 999px;
        margin-bottom: 0.5rem;
        box-shadow: 0 4px 10px rgba(255, 75, 75, 0.3);
    }
    .source-tag {
        display: inline-block;
        padding: 0.15rem 0.6rem;
        font-size: 0.8rem;
        font-weight: 600;
        border-radius: 6px;
        background-color: rgba(128, 128, 128, 0.15);
        margin-right: 0.4rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("📰 Hệ thống Phân loại & Tóm tắt Tin tức Tiếng Việt")
st.caption("Tự động nhận diện chủ đề, trích xuất tóm tắt TextRank và gợi ý bài viết liên quan.")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_DIR / "best_model.joblib")


@st.cache_data(ttl=600, show_spinner=False)
def cached_recommendations(text, label):
    return recommend_articles(text, label)


def _save_web_articles(articles, label):
    """Chạy nền: tải nội dung đầy đủ từng bài gợi ý rồi lưu vào kho."""
    items = []
    for a in articles:
        try:
            _, full = fetch_article(a["url"])
            content, ctype = full, "full"
        except Exception:
            content, ctype = a["content"], "rss_summary"
        items.append(
            dict(
                title=a["title"],
                content=content,
                label=label,
                source=a["source"],
                url=a["url"],
                label_source="rss_category",
                confidence=1.0,
                content_type=ctype,
            )
        )
    kho.add_articles(items)


def save_to_kho(content, title, url, label, confidence, web_articles):
    """Lưu bài người dùng nhập (ngay) và các bài gợi ý từ web (chạy nền) vào kho."""
    kho.add_articles(
        [
            dict(
                title=title,
                content=content,
                label=label,
                source=detect_source(url) or ("link" if url else "dán nội dung"),
                url=url,
                label_source="predicted",
                confidence=confidence,
                content_type="full",
            )
        ]
    )
    if web_articles:
        threading.Thread(
            target=_save_web_articles, args=(web_articles, label), daemon=True
        ).start()


def render_article_card(article, is_kho=False):
    """Hiển thị từng bài báo dưới dạng thẻ (Card) có viền gọn gàng."""
    with st.container(border=True):
        st.markdown(f"**{article['title']}**")

        # Dòng metadata dạng tag nhỏ
        meta_html = f"<span class='source-tag'>📌 {article['source']}</span>"
        if is_kho:
            meta_html += f"<span class='source-tag'>🏷️ {article['label']}</span>"
        meta_html += f"<span class='source-tag'>🎯 Tương đồng: {article['score']:.1%}</span>"
        if is_kho and article.get("origin") == "user":
            meta_html += "<span class='source-tag'>👤 Người dùng thêm</span>"
        st.markdown(meta_html, unsafe_allow_html=True)

        # Trích đoạn ngắn
        preview = article["content"][:220].strip()
        st.caption(f"{preview}...")

        if article.get("url"):
            st.link_button("Đọc bài gốc ↗", article["url"], use_container_width=True)


def show_prediction(content, title="", url=""):
    text = f"{title}. {content}" if title else content
    model = load_model()
    proba = model.predict_proba([preprocess_for_model(text)])[0]
    s = pd.Series(proba, index=model.classes_).sort_values(ascending=False)
    label, confidence = s.index[0], float(s.iloc[0])

    st.divider()

    # =========================================================================
    # KHU VỰC 1: CHIA 2 CỘT - [TAG CHỦ ĐỀ] VÀ [TÓM TẮT VĂN BẢN]
    # =========================================================================
    col_tag, col_sum = st.columns([1, 1.35], gap="large")

    with col_tag:
        with st.container(border=True):
            st.subheader("🏷️ Tag Chủ đề Dự đoán")
            st.markdown(f"<div class='topic-badge'>{label.upper()}</div>", unsafe_allow_html=True)
            st.metric(label="Độ tin cậy của mô hình", value=f"{confidence:.1%}")

            if confidence < 0.6:
                st.warning("Độ tin cậy thấp: bài viết có thể giao thoa giữa hai chủ đề.")

            with st.expander("📊 Xem chi tiết xác suất các chủ đề khác", expanded=True):
                st.bar_chart(s, height=220)

    with col_sum:
        with st.container(border=True):
            st.subheader("📝 Tóm tắt Văn bản (TextRank)")
            summary = summarize(content, n_sentences=3, title=title)
            if summary:
                st.info(summary)
                st.caption("✨ Hệ thống tự động trích xuất 3 câu mang trọng số thông tin cao nhất từ bài gốc.")
            else:
                st.warning("Không tóm tắt được bài này do nội dung gốc quá ngắn.")

    st.divider()

    # =========================================================================
    # KHU VỰC 2: CHIA 2 CỘT - [BÀI TRONG KHO] VÀ [BÀI TƯƠNG TỰ TRÊN WEB]
    # =========================================================================
    col_kho, col_web = st.columns(2, gap="large")

    # Tìm trong kho TRƯỚC khi lưu bài hiện tại để tránh tự gợi ý chính nó
    with col_kho:
        st.subheader("🗄️ Bài tương tự trong kho dữ liệu")
        with st.spinner("Đang tìm kiếm trong kho..."):
            kho_articles = kho.similar_in_kho(text, exclude_url=url)

        if not kho_articles:
            st.info("Chưa có bài viết tương tự nào trong kho lưu trữ.")
        else:
            for a in kho_articles:
                render_article_card(a, is_kho=True)

    with col_web:
        st.subheader("🌐 Bài báo tương tự mới nhất trên Web")
        with st.spinner("Đang quét RSS từ VnExpress, Dân trí, Tuổi Trẻ..."):
            web_articles = cached_recommendations(text, label)

        if not web_articles:
            st.info("Không tìm thấy bài phù hợp hoặc nguồn RSS đang gián đoạn.")
        else:
            for a in web_articles:
                render_article_card(a, is_kho=False)
            st.caption("💡 Gợi ý đối chiếu qua tiêu đề & mô tả RSS của các báo lớn.")

    # Lưu dữ liệu vào kho
    save_to_kho(content, title, url, label, confidence, web_articles)
    st.toast("Đã lưu bài viết vào kho dữ liệu!", icon="✅")


# =============================================================================
# GIAO DIỆN CHÍNH (TABS)
# =============================================================================
tab1, tab2 = st.tabs(["🔍 Phân tích & Dự đoán", "📈 Đánh giá Mô hình"])

with tab1:
    with st.container(border=True):
        mode = st.radio(
            "Chọn phương thức nhập liệu:",
            ["Nhập link bài báo", "Dán nội dung văn bản"],
            horizontal=True,
        )

        if mode == "Dán nội dung văn bản":
            text = st.text_area(
                "Nội dung bài báo:",
                height=200,
                placeholder="Dán toàn bộ nội dung bài báo tiếng Việt vào đây...",
            )
            if st.button("🚀 Phân tích văn bản", type="primary") and text.strip():
                if len(text.split()) < 30:
                    st.warning("Văn bản hơi ngắn (dưới 30 từ), kết quả phân loại có thể kém chính xác.")
                show_prediction(text)
        else:
            col_url, col_btn = st.columns([4, 1], vertical_alignment="bottom")
            with col_url:
                url = st.text_input(
                    "Đường dẫn (URL) bài báo:",
                    placeholder="https://vnexpress.net/....html (Hỗ trợ tốt VnExpress, Dân trí, Tuổi Trẻ)",
                )
            with col_btn:
                submit_url = st.button("🚀 Lấy bài & Phân tích", type="primary", use_container_width=True)

            if submit_url and url.strip():
                try:
                    with st.spinner("Đang tải nội dung từ đường dẫn..."):
                        title, content = fetch_article(url)
                except ValueError as e:
                    st.error(str(e))
                else:
                    with st.expander("📄 Xem nội dung bài báo gốc đã trích xuất", expanded=False):
                        st.markdown(f"### {title}")
                        st.write(content[:1200] + ("..." if len(content) > 1200 else ""))
                    show_prediction(content, title, url.strip())

with tab2:
    mp = RESULT_DIR / "metrics.json"
    if mp.exists():
        st.subheader("Bảng so sánh hiệu năng các mô hình")
        m = json.loads(mp.read_text(encoding="utf-8"))
        rows = [
            dict(
                Mô_hình=k,
                Accuracy=f"{v['test_accuracy']:.2%}",
                F1_Macro=f"{v['test_f1_macro']:.4f}",
                CV_F1=f"{v['cv_f1_mean']:.4f} ± {v['cv_f1_std']:.4f}",
                Thời_gian_Train_s=round(v["train_time_s"], 3),
                Tốc_độ_Dự_đoán_ms=round(v["predict_ms_per_doc"], 3),
            )
            for k, v in m.items()
            if not k.startswith("_")
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        if (RESULT_DIR / "model_comparison.png").exists():
            st.subheader("Biểu đồ so sánh trực quan")
            st.image(str(RESULT_DIR / "model_comparison.png"), use_container_width=True)

        conf_imgs = sorted(RESULT_DIR.glob("confusion_*.png"))
        if conf_imgs:
            st.subheader("Ma trận nhầm lẫn (Confusion Matrix)")
            img_cols = st.columns(len(conf_imgs))
            for idx, p in enumerate(conf_imgs):
                with img_cols[idx]:
                    st.image(str(p), caption=p.stem, use_container_width=True)
    else:
        st.info("Chưa có dữ liệu đánh giá. Hãy chạy `python src/train.py` trước.")