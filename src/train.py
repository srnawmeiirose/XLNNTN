"""Bước 4-6: TF-IDF + (NB | LR | SVM), GridSearchCV 5-fold, đánh giá trên tập kiểm thử.
Chạy: python src/train.py
Kết quả: results/metrics.json, model_comparison.png, confusion_*.png, errors_best.csv; models/best_model.joblib
"""
import json, time
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from config import *


def make_tfidf(ngram=(1, 2)):
    return TfidfVectorizer(ngram_range=ngram, max_features=50000, min_df=2,
                           sublinear_tf=True, token_pattern=r"\S+", lowercase=False)


MODELS = {
    "Naive Bayes": (MultinomialNB(), {"clf__alpha": [0.01, 0.05, 0.1, 0.5, 1.0]}),
    "Logistic Regression": (LogisticRegression(max_iter=2000), {"clf__C": [1, 10, 100]}),
    "SVM (LinearSVC)": (LinearSVC(), {"clf__C": [0.1, 0.5, 1, 5]}),
}


def plot_cm(y_true, y_pred, title, path):
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    plt.figure(figsize=(6.5, 5.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=LABELS, yticklabels=LABELS)
    plt.xlabel("Dự đoán"); plt.ylabel("Thực tế"); plt.title(title)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def main():
    RESULT_DIR.mkdir(exist_ok=True); MODEL_DIR.mkdir(exist_ok=True)
    train, test = pd.read_csv(TRAIN_CSV), pd.read_csv(TEST_CSV)
    Xtr, ytr = train["text"].fillna(""), train["label"]
    Xte, yte = test["text"].fillna(""), test["label"]
    cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)

    results, fitted = {}, {}
    for name, (clf, grid) in MODELS.items():
        print(f"== {name}")
        pipe = Pipeline([("tfidf", make_tfidf()), ("clf", clf)])
        gs = GridSearchCV(pipe, grid, cv=cv, scoring="f1_macro", n_jobs=-1, refit=True)
        gs.fit(Xtr, ytr)
        i = gs.best_index_
        t0 = time.perf_counter(); pred = gs.predict(Xte); t_pred = time.perf_counter() - t0
        rep = classification_report(yte, pred, labels=LABELS, output_dict=True, zero_division=0)
        results[name] = dict(
            best_params=gs.best_params_,
            cv_f1_mean=float(gs.cv_results_["mean_test_score"][i]),
            cv_f1_std=float(gs.cv_results_["std_test_score"][i]),
            train_time_s=float(gs.refit_time_),      # thời gian fit lại trên toàn bộ tập huấn luyện
            predict_time_s=t_pred,
            predict_ms_per_doc=1000 * t_pred / len(Xte),
            test_accuracy=accuracy_score(yte, pred),
            test_f1_macro=f1_score(yte, pred, average="macro"),
            report=rep,
        )
        fitted[name] = gs.best_estimator_
        plot_cm(yte, pred, name, RESULT_DIR / f"confusion_{name.split()[0].lower()}.png")
        print({k: v for k, v in results[name].items() if k != "report"})

    # chọn mô hình tốt nhất theo CV (không nhìn tập kiểm thử)
    best = max(results, key=lambda n: results[n]["cv_f1_mean"])
    print("Mô hình tốt nhất theo CV:", best)
    best_pipe = fitted[best]

    # phân tích lỗi
    pred = best_pipe.predict(Xte)
    err = test.assign(pred=pred)
    err = err[err["label"] != err["pred"]][["label", "pred", "source", "title", "url"]]
    err.to_csv(RESULT_DIR / "errors_best.csv", index=False, encoding="utf-8-sig")
    pairs = err.groupby(["label", "pred"]).size().sort_values(ascending=False).reset_index(name="so_bai")
    pairs.to_csv(RESULT_DIR / "top_confusions.csv", index=False, encoding="utf-8-sig")
    print(pairs.head(8))

    # mô hình cho demo: nếu là SVM thì hiệu chuẩn để có xác suất
    if "SVM" in best:
        C = results[best]["best_params"]["clf__C"]
        demo = Pipeline([("tfidf", make_tfidf()), ("clf", CalibratedClassifierCV(LinearSVC(C=C), cv=5))])
        demo.fit(Xtr, ytr)
    else:
        demo = best_pipe
    joblib.dump(demo, MODEL_DIR / "best_model.joblib")
    results["_best_model"] = best

    (RESULT_DIR / "metrics.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    names = [n for n in results if not n.startswith("_")]
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    ax[0].bar(names, [results[n]["test_f1_macro"] for n in names]); ax[0].set_title("F1 macro (kiểm thử)")
    ax[1].bar(names, [results[n]["train_time_s"] for n in names]); ax[1].set_title("Thời gian huấn luyện (s)")
    ax[2].bar(names, [results[n]["predict_ms_per_doc"] for n in names]); ax[2].set_title("Thời gian dự đoán (ms/bài)")
    for a in ax:
        a.tick_params(axis="x", rotation=20)
    plt.tight_layout(); plt.savefig(RESULT_DIR / "model_comparison.png", dpi=150); plt.close()


if __name__ == "__main__":
    main()
