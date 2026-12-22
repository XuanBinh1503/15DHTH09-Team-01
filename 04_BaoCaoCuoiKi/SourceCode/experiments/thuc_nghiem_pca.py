import time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

BASE_DIR = Path(__file__).resolve().parent.parent
print("1. Đang đọc dữ liệu từ data/data_weather.npz...")
data = np.load(BASE_DIR / "data" / "data_weather.npz")
X = data["X"].astype(np.float64)

X_centered = X - np.mean(X, axis=0)
n, p = X_centered.shape

# ---------------------------------------------------------
# A. SO SÁNH THỜI GIAN THỰC TẾ (COVARIANCE vs GRAM)
# ---------------------------------------------------------
print(f"\n2. BẮT ĐẦU ĐO THỜI GIAN TRÊN MA TRẬN {n} x {p}:")

print(" -> Đang tính Covariance và Phân rã trị riêng (X^T X)...")
t0_cov = time.time()
Cov = np.dot(X_centered.T, X_centered) / (n - 1)
_ = np.linalg.eigh(Cov)
time_cov = time.time() - t0_cov
print(f"    => [XONG] Thời gian chạy X^T X: {time_cov:.4f} giây")

print("\n -> Đang tính Gram Matrix và Phân rã trị riêng (X X^T)...")
t0_gram = time.time()
Gram = np.dot(X_centered, X_centered.T) / (n - 1)
_ = np.linalg.eigh(Gram)
time_gram = time.time() - t0_gram
print(f"    => [XONG] Thời gian chạy XX^T: {time_gram:.4f} giây (Nhanh hơn {time_cov / max(time_gram, 1e-9):.1f}x)")

# ---------------------------------------------------------
# B. KHẢO SÁT HẠNG MA TRẬN MIN(N-1, P)
# ---------------------------------------------------------
print("\n3. Đang khảo sát Hạng ma trận...")
ratios = [0.1, 0.25, 0.5, 1.0]
results = []
for r in ratios:
    n_samples = int(X.shape[0] * r)
    X_subset = X[:n_samples]
    X_subset_centered = X_subset - np.mean(X_subset, axis=0)
    rank = int(np.linalg.matrix_rank(X_subset_centered))
    results.append({
        "Ty_le": f"{int(r * 100)}%",
        "So_mau(n)": n_samples,
        "Tran_ly_thuyet": min(n_samples - 1, p),
        "Hang_thuc_te": rank,
    })

res_dir = BASE_DIR / "results"
hinh_dir = res_dir / "hinh"
hinh_dir.mkdir(parents=True, exist_ok=True)
pd.DataFrame(results).to_csv(res_dir / "khao_sat_hang_matran.csv", index=False)

# ---------------------------------------------------------
# C. PHƯƠNG SAI TÍCH LŨY (MỐC 90%, 95%) & TÁI TẠO ẢNH
# ---------------------------------------------------------
print("\n4. Đang tính phương sai tích lũy & vẽ đồ thị PCA...")
pca_full = PCA(n_components=min(n - 1, 300), random_state=2026).fit(X)
cum_var = np.cumsum(pca_full.explained_variance_ratio_)
for thresh in [0.80, 0.90, 0.95]:
    idx = int(np.searchsorted(cum_var, thresh) + 1)
    print(f"   • Số thành phần giữ >= {int(thresh * 100)}% phương sai: k = {idx}")

plt.figure(figsize=(8, 5))
plt.plot(np.arange(1, len(cum_var) + 1), cum_var, "g-", linewidth=2, label="Phương sai tích lũy")
plt.axhline(y=0.90, color="r", linestyle="--", label="Ngưỡng 90%")
plt.axhline(y=0.95, color="b", linestyle=":", label="Ngưỡng 95%")
plt.title("Phương sai tích lũy (Cumulative Explained Variance)")
plt.xlabel("Số thành phần chính (k)")
plt.ylabel("Tỷ lệ phương sai tích lũy")
plt.legend()
plt.tight_layout()
plt.savefig(hinh_dir / "phuong_sai_tich_luy.png")
plt.close()

# Tái tạo ảnh từ cùng pca_full đã fit (không fit lại 3 lần)
sample_img = X[0].reshape(1, -1)
Z_sample = pca_full.transform(sample_img)
fig, axes = plt.subplots(1, 4, figsize=(12, 4))
axes[0].imshow(np.clip(sample_img.reshape(64, 64, 3), 0, 1))
axes[0].set_title("Ảnh gốc")
axes[0].axis("off")
for i, k in enumerate([10, 50, 200]):
    X_rec = pca_full.mean_ + Z_sample[:, :k] @ pca_full.components_[:k]
    axes[i + 1].imshow(np.clip(X_rec.reshape(64, 64, 3), 0, 1))
    axes[i + 1].set_title(f"K={k}")
    axes[i + 1].axis("off")
plt.tight_layout()
plt.savefig(hinh_dir / "dung_nguoc_anh.png")
plt.close()
