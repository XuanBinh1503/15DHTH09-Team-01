
import time
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import StratifiedKFold, validation_curve
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


# ==========================================================
# 1. KHỞI TẠO 3 THUẬT TOÁN PHÂN LỚP KHÁC HỌ
# ==========================================================

def get_classifiers():
    """Khởi tạo 3 mô hình thuộc 3 họ nguyên lý khác nhau."""

    return {
        "Logistic Regression (Tuyến tính)": LogisticRegression(
            max_iter=1000,
            random_state=42
        ),

        "Random Forest (Cây/Tập hợp)": RandomForestClassifier(
            random_state=42
        ),

        "k-NN (Khoảng cách)": KNeighborsClassifier(
            n_neighbors=5
        )
    }


# ==========================================================
# 2. ĐÁNH GIÁ STRATIFIED 5-FOLD CV VÀ ĐO THỜI GIAN
# ==========================================================

def evaluate_and_save_cv(X, y, output_csv="results/phan_lop_cv.csv"):
    """
    Thực hiện Stratified 5-Fold CV.
    Tính Accuracy, Macro-F1, Precision, Recall.
    Đo thời gian fit bằng time.perf_counter().
    Xuất kết quả mean ± std ra CSV.
    """

    # Chuyển dữ liệu về NumPy
    X = np.asarray(X)
    y = np.asarray(y)

    # Tạo thư mục lưu kết quả
    output_dir = os.path.dirname(output_csv)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    # Thiết lập Stratified 5-Fold
    skf = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    models = get_classifiers()
    results = []

    for name, model in models.items():

        accs = []
        f1s = []
        precs = []
        recs = []
        fit_times = []

        for train_idx, val_idx in skf.split(X, y):

            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]

            # Tạo bản sao mô hình mới cho từng fold
            current_model = clone(model)

            # Đo thời gian huấn luyện
            start_time = time.perf_counter()
            current_model.fit(X_train, y_train)
            end_time = time.perf_counter()

            fit_times.append(end_time - start_time)

            # Dự đoán trên tập validation
            y_pred = current_model.predict(X_val)

            # Tính các chỉ số đánh giá
            accs.append(accuracy_score(y_val, y_pred))

            p, r, f, _ = precision_recall_fscore_support(
                y_val,
                y_pred,
                average="macro",
                zero_division=0
            )

            precs.append(p)
            recs.append(r)
            f1s.append(f)

        # Tổng hợp kết quả 5 fold
        results.append({
            "Model": name,

            "Accuracy": f"{np.mean(accs):.4f} ± {np.std(accs):.4f}",

            "Macro-F1": f"{np.mean(f1s):.4f} ± {np.std(f1s):.4f}",

            "Precision": f"{np.mean(precs):.4f} ± {np.std(precs):.4f}",

            "Recall": f"{np.mean(recs):.4f} ± {np.std(recs):.4f}",

            "Avg Fit Time (s)": f"{np.mean(fit_times):.4f}",

            "Std Fit Time (s)": f"{np.std(fit_times):.4f}"
        })

    # Xuất bảng kết quả
    df_results = pd.DataFrame(results)

    df_results.to_csv(
        output_csv,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"Đã lưu kết quả 5-Fold CV tại: {output_csv}")

    return df_results


# ==========================================================
# 3. VALIDATION CURVE - RANDOM FOREST
# ==========================================================

def plot_and_save_validation_curve(
    X,
    y,
    output_img="results/hinh/validation_curve_rf.png"
):
    """
    Khảo sát Validation Curve của Random Forest
    theo max_depth từ 1 đến 20.
    """

    X = np.asarray(X)
    y = np.asarray(y)

    output_dir = os.path.dirname(output_img)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    model = RandomForestClassifier(random_state=42)

    param_range = np.arange(1, 21)

    skf = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    train_scores, val_scores = validation_curve(
        estimator=model,
        X=X,
        y=y,
        param_name="max_depth",
        param_range=param_range,
        scoring="accuracy",
        cv=skf,
        n_jobs=-1
    )

    train_mean = np.mean(train_scores, axis=1)
    train_std = np.std(train_scores, axis=1)

    val_mean = np.mean(val_scores, axis=1)
    val_std = np.std(val_scores, axis=1)

    best_idx = np.argmax(val_mean)
    best_depth = param_range[best_idx]
    best_score = val_mean[best_idx]

    # Khởi tạo biểu đồ
    plt.figure(figsize=(10, 6))

    # ==========================================
    # 1. TÔ MÀU CÁC VÙNG UNDERFITTING / BALANCE / OVERFITTING
    # ==========================================

    # ==========================================
# 3 VÙNG UNDERFITTING - OPTIMAL - OVERFITTING
# ==========================================

    plt.axvspan(
        0.5, 2.5,
        color="red",
        alpha=0.12,
        label="Underfitting"
    )

    plt.axvspan(
        2.5, 10.5,
        color="green",
        alpha=0.12,
        label="Optimal Balance"
    )

    plt.axvspan(
        10.5, 20.5,
        color="purple",
        alpha=0.12,
        label="Overfitting"
    )

    # ==========================================
    # 2. VẼ TRAINING SCORE
    # ==========================================

    plt.plot(
        param_range,
        train_mean,
        label="Training Score",
        color="blue",
        marker="o",
        zorder=3
    )

    plt.fill_between(
        param_range,
        train_mean - train_std,
        train_mean + train_std,
        color="blue",
        alpha=0.12
    )

    # ==========================================
    # 3. VẼ VALIDATION SCORE
    # ==========================================

    plt.plot(
        param_range,
        val_mean,
        label="Validation Score",
        color="orange",
        marker="s",
        zorder=3
    )

    plt.fill_between(
        param_range,
        val_mean - val_std,
        val_mean + val_std,
        color="orange",
        alpha=0.12
    )

    # ==========================================
    # 4. ĐÁNH DẤU VALIDATION SCORE CAO NHẤT
    # ==========================================

    plt.axvline(
        best_depth,
        color="black",
        linestyle="--",
        label=f"Best max_depth = {best_depth}",
        zorder=2
    )

    plt.scatter(
        best_depth,
        best_score,
        color="black",
        s=70,
        zorder=5
    )

    # ==========================================
    # 5. HOÀN THIỆN BIỂU ĐỒ
    # ==========================================

    plt.title("Validation Curve - Random Forest (max_depth)")
    plt.xlabel("Max Depth")
    plt.ylabel("Accuracy Score")

    plt.xticks(param_range)
    plt.ylim(0, 1.05)

    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        output_img,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Đã lưu Validation Curve tại: {output_img}")
    print(f"Best max_depth: {best_depth}")
    print(f"Best Validation Accuracy: {best_score:.4f}")

    # In bảng điểm để kiểm tra từng độ sâu
    df_curve = pd.DataFrame({
        "Max Depth": param_range,
        "Training Mean": train_mean,
        "Validation Mean": val_mean,
        "Training Std": train_std,
        "Validation Std": val_std
    })

    print("\nKẾT QUẢ VALIDATION CURVE:")
    print(df_curve.round(4).to_string(index=False))

    return best_depth, best_score
