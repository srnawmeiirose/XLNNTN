"""Demo web: streamlit run app.py
Hai cách nhập: dán nội dung bài báo, hoặc nhập link bài báo."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))

import joblib
import pandas as pd
import streamlit as st
from config import MODEL_DIR, RESULT_DIR
from web_recommender import recommend_articles

from urllib.parse import urlparse
from preprocess import preprocess_for_model
from fetch_article import fetch_article

st.set_page_config(page_title="Phân loại tin tức tiếng Việt", page_icon="📰")
st.title("📰 Phân loại tin tức tiếng Việt")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_DIR / "best_model.joblib")


@st.cache_data(ttl=600, show_spinner=False)
def cached_recommendations(text, label):
    return recommend_articles(text, label)


def show_recommendations(text, label):
    st.subheader("Bài báo có nội dung tương tự trên web")
    with st.spinner("Đang tìm bài từ VnExpress, Dân trí và Tuổi Trẻ..."):
        articles = cached_recommendations(text, label)
    if not articles:
        st.info("Chưa tìm được bài phù hợp hoặc các nguồn báo đang không truy cập được.")
        return
    for article in articles:
        st.markdown("### " + article["title"])
        st.caption(f"Nguồn: {article['source']} | Độ tương đồng: {article['score']:.1%}")
        st.write(article["content"][:300] + "…")
        st.link_button("Đọc bài báo", article["url"])
    st.caption("Gợi ý dựa trên tiêu đề và mô tả RSS của các báo; điểm tương đồng không phải xác suất dự đoán.")

def show_prediction(text):
    model = load_model()
    proba = model.predict_proba([preprocess_for_model(text)])[0]
    s = pd.Series(proba, index=model.classes_).sort_values(ascending=False)
    st.success(f"Chủ đề dự đoán: **{s.index[0]}** ({s.iloc[0]:.1%})")
    st.bar_chart(s)
    if s.iloc[0] < 0.6:
        st.caption("Độ tin cậy thấp: bài có thể nằm giữa hai chủ đề (ví dụ Kinh tế và Công nghệ).")
    show_recommendations(text, s.index[0])


tab1, tab2 = st.tabs(["Dự đoán", "Kết quả mô hình"])

with tab1:
    mode = st.radio("Cách nhập bài báo", ["Dán nội dung", "Nhập link"], horizontal=True)

    if mode == "Dán nội dung":
        text = st.text_area("Dán nội dung bài báo:", height=250)
        if st.button("Dự đoán") and text.strip():
            if len(text.split()) < 30:
                st.warning("Bài hơi ngắn (dưới 30 từ), kết quả có thể kém chính xác.")
            show_prediction(text)
    else:
        url = st.text_input("Dán link bài báo (VnExpress, Dân trí, Tuổi Trẻ hoạt động tốt nhất):",
                            placeholder="https://vnexpress.net/....html")
        if st.button("Lấy bài và dự đoán") and url.strip():
            try:
                with st.spinner("Đang tải bài báo..."):
                    title, content = fetch_article(url)
            except ValueError as e:
                st.error(str(e))
            else:
                with st.expander("Nội dung đã lấy được", expanded=False):
                    st.markdown(f"**{title}**")
                    st.write(content[:800] + ("..." if len(content) > 800 else ""))
                show_prediction(f"{title}. {content}")

with tab2:
    mp = RESULT_DIR / "metrics.json"
    if mp.exists():
        m = json.loads(mp.read_text(encoding="utf-8"))
        rows = [dict(mô_hình=k, accuracy=v["test_accuracy"], f1_macro=v["test_f1_macro"],
                     cv_f1=f'{v["cv_f1_mean"]:.4f} ± {v["cv_f1_std"]:.4f}',
                     train_s=v["train_time_s"], predict_ms_mỗi_bài=v["predict_ms_per_doc"])
                for k, v in m.items() if not k.startswith("_")]
        st.dataframe(pd.DataFrame(rows))
        if (RESULT_DIR / "model_comparison.png").exists():
            st.image(str(RESULT_DIR / "model_comparison.png"))
        for p in sorted(RESULT_DIR.glob("confusion_*.png")):
            st.image(str(p), width=450)
    else:
        st.info("Chưa có kết quả. Hãy chạy src/train.py trước.")


