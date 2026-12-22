import time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    confusion_matrix,
    f1_score,
    normalized_mutual_info_score,
    silhouette_score,
)


def majority_vote_accuracy(y_true, cluster_preds, n_clusters):
    """Gán nhãn đa số cho từng cụm rồi tính độ chính xác đối chứng."""
    mapped = np.zeros_like(cluster_preds)
    for c in range(n_clusters):
        mask = cluster_preds == c
        if np.any(mask):
            mapped[mask] = np.bincount(y_true[mask]).argmax()
    return float(accuracy_score(y_true, mapped))


def extract_hsv_features(X_rgb, bins=16):
    """Trích đặc trưng 2 chiều (S, V trung bình) và biểu đồ màu HSV (3*bins chiều)."""
    n = X_rgb.shape[0]
    X_u8 = np.clip(X_rgb.reshape(n, 64, 64, 3) * 255.0, 0, 255).astype(np.uint8)
    manual, hists = [], []
    for i in range(n):
        hsv = np.asarray(Image.fromarray(X_u8[i]).convert("HSV"), dtype=np.float32) / 255.0
        manual.append([hsv[..., 1].mean(), hsv[..., 2].mean()])
        h_hist = np.histogram(hsv[..., 0], bins=bins, range=(0.0, 1.0))[0]
        s_hist = np.histogram(hsv[..., 1], bins=bins, range=(0.0, 1.0))[0]
        v_hist = np.histogram(hsv[..., 2], bins=bins, range=(0.0, 1.0))[0]
        vec = np.concatenate([h_hist, s_hist, v_hist]).astype(np.float32)
        vec /= vec.sum() + 1e-9
        hists.append(vec)
    return np.array(manual, dtype=np.float32), np.array(hists, dtype=np.float32)


BASE_DIR = Path(__file__).resolve().parent.parent
print("1. Đang nạp dữ liệu từ data/data_weather.npz...")
data = np.load(BASE_DIR / "data" / "data_weather.npz")
X = data["X"].astype(np.float32)
y = data["y"].astype(np.int64)
class_names = list(data["classes"])
k_clusters = len(class_names)

X_manual, X_hsv_hist = extract_hsv_features(X, bins=16)
print(f"=> Đã đọc {len(y)} ảnh, {k_clusters} lớp: {class_names}")

# ---------------------------------------------------------
# A. CHẠY BASELINE (MỐC ĐỐI CHỨNG)
# ---------------------------------------------------------
print("\n2. Đang huấn luyện Baseline...")
results = []
y_test_last, preds_lr_last = None, None

for seed in [42, 100, 2026]:
    rng = np.random.default_rng(seed)

    # 1. Random
    t0 = time.time()
    preds_random = rng.integers(0, k_clusters, size=len(y))
    results.append({
        "Model": "Random", "Seed": seed,
        "ARI": adjusted_rand_score(y, preds_random),
        "NMI": normalized_mutual_info_score(y, preds_random),
        "Acc_Majority": majority_vote_accuracy(y, preds_random, k_clusters),
        "Time": time.time() - t0,
    })

    # 2. KMeans Raw (12.288 chiều)
    t0 = time.time()
    preds_raw = KMeans(n_clusters=k_clusters, random_state=seed, n_init=10).fit_predict(X)
    results.append({
        "Model": "KMeans_Raw", "Seed": seed,
        "ARI": adjusted_rand_score(y, preds_raw),
        "NMI": normalized_mutual_info_score(y, preds_raw),
        "Acc_Majority": majority_vote_accuracy(y, preds_raw, k_clusters),
        "Time": time.time() - t0,
    })

    # 3. KMeans Manual (2 đặc trưng S, V)
    t0 = time.time()
    preds_manual = KMeans(n_clusters=k_clusters, random_state=seed, n_init=10).fit_predict(X_manual)
    results.append({
        "Model": "KMeans_Manual", "Seed": seed,
        "ARI": adjusted_rand_score(y, preds_manual),
        "NMI": normalized_mutual_info_score(y, preds_manual),
        "Acc_Majority": majority_vote_accuracy(y, preds_manual, k_clusters),
        "Time": time.time() - t0,
    })

    # 4. KMeans HSV Histogram (48 chiều) - mở rộng mức Xuất sắc
    t0 = time.time()
    preds_hsv = KMeans(n_clusters=k_clusters, random_state=seed, n_init=10).fit_predict(X_hsv_hist)
    results.append({
        "Model": "KMeans_HSV", "Seed": seed,
        "ARI": adjusted_rand_score(y, preds_hsv),
        "NMI": normalized_mutual_info_score(y, preds_hsv),
        "Acc_Majority": majority_vote_accuracy(y, preds_hsv, k_clusters),
        "Time": time.time() - t0,
    })

    # 5. Logistic Regression (có giám sát)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
    t0 = time.time()
    lr = LogisticRegression(max_iter=1000, solver="saga", random_state=seed)
    lr.fit(X_train, y_train)
    preds_lr = lr.predict(X_test)
    results.append({
        "Model": "Logistic_Reg", "Seed": seed,
        "ARI": adjusted_rand_score(y_test, preds_lr),
        "NMI": normalized_mutual_info_score(y_test, preds_lr),
        "Acc_Majority": accuracy_score(y_test, preds_lr),
        "Time": time.time() - t0,
    })
    y_test_last, preds_lr_last = y_test, preds_lr

# Kiểm định chéo phân tầng 5 phần cho Logistic Regression (Macro-F1)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_f1 = cross_val_score(LogisticRegression(max_iter=1000, solver="lbfgs"), X, y, cv=skf, scoring="f1_macro")
print(f"=> LogisticRegression 5-fold Stratified CV Macro-F1: {cv_f1.mean():.4f} +/- {cv_f1.std(ddof=1):.4f}")

res_dir = BASE_DIR / "results"
hinh_dir = res_dir / "hinh"
hinh_dir.mkdir(parents=True, exist_ok=True)
pd.DataFrame(results).to_csv(res_dir / "baseline.csv", index=False)

# ---------------------------------------------------------
# B. QUÉT K VÀ MA TRẬN NHẦM LẪN
# ---------------------------------------------------------
print("\n3. Đang quét K và vẽ ma trận...")
k_values = range(2, 11)
inertias, silhouettes, quet_k_results = [], [], []

for k in k_values:
    km = KMeans(n_clusters=k, random_state=2026, n_init=10)
    preds = km.fit_predict(X)
    inertia = km.inertia_
    sil_score = silhouette_score(X, preds)
    inertias.append(inertia)
    silhouettes.append(sil_score)
    quet_k_results.append({"K": k, "Inertia": inertia, "Silhouette": sil_score})

pd.DataFrame(quet_k_results).to_csv(res_dir / "quet_k.csv", index=False)

fig, ax1 = plt.subplots(figsize=(8, 5))
ax1.plot(k_values, inertias, "bo-", label="Inertia (WCSS)")
ax1.set_xlabel("Số lượng cụm (K)")
ax1.set_ylabel("Quán tính Inertia", color="b")
ax2 = ax1.twinx()
ax2.plot(k_values, silhouettes, "rs-", label="Silhouette Score")
ax2.set_ylabel("Điểm Silhouette", color="r")
plt.title("Đồ thị Thực nghiệm Quét K")
plt.savefig(hinh_dir / "do_thi_quet_k.png")
plt.close()

cm_lr = confusion_matrix(y_test_last, preds_lr_last)
fig_cm, ax_cm = plt.subplots(figsize=(8, 6))
im = ax_cm.imshow(cm_lr, cmap="Blues")
fig_cm.colorbar(im, ax=ax_cm)
ax_cm.set_xticks(np.arange(len(class_names)), labels=class_names)
ax_cm.set_yticks(np.arange(len(class_names)), labels=class_names)
for i in range(cm_lr.shape[0]):
    for j in range(cm_lr.shape[1]):
        ax_cm.text(j, i, str(cm_lr[i, j]), ha="center", va="center",
                   color="white" if cm_lr[i, j] > cm_lr.max() / 2 else "black")
ax_cm.set_title("Ma Trận Nhầm Lẫn (Confusion Matrix)")
ax_cm.set_ylabel("Nhãn Thực Tế (Actual)")
ax_cm.set_xlabel("Nhãn Dự Đoán (Predicted)")
plt.tight_layout()
plt.savefig(hinh_dir / "ma_tran_nham_lan.png")
plt.close(fig_cm)
print("=> Hoàn tất đánh giá mô hình và lưu baseline.csv, quet_k.csv.")
