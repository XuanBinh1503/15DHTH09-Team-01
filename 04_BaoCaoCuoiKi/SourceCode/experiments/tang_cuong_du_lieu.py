from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageEnhance
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.model_selection import train_test_split


def goc_chinh(V1, V2):
    """Tính góc chính lớn nhất (độ) giữa hai không gian con trực chuẩn theo hàng."""
    s = np.linalg.svd(V1 @ V2.T, compute_uv=False)
    return float(np.degrees(np.arccos(np.clip(s, -1.0, 1.0))).max())


BASE_DIR = Path(__file__).resolve().parent.parent
print("1. Đang nạp dữ liệu từ data/data_weather.npz và chia Train/Test phân tầng...")
data = np.load(BASE_DIR / "data" / "data_weather.npz")
X = data["X"].astype(np.float32)
y = data["y"].astype(np.int64)

# Chia Train/Test phân tầng TRƯỚC khi tăng cường để tránh rò rỉ dữ liệu
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=2026
)

X_train_aug, y_train_aug, is_orig = [], [], []
for row, lbl in zip(X_train, y_train):
    img_arr = np.clip(row.reshape(64, 64, 3) * 255.0, 0, 255).astype(np.uint8)
    img = Image.fromarray(img_arr)

    X_train_aug.append(row)
    y_train_aug.append(lbl)
    is_orig.append(True)

    X_train_aug.append((np.fliplr(img_arr).astype(np.float32) / 255.0).reshape(-1))
    y_train_aug.append(lbl)
    is_orig.append(False)

    bright = np.asarray(ImageEnhance.Brightness(img).enhance(1.2), dtype=np.float32) / 255.0
    X_train_aug.append(bright.reshape(-1))
    y_train_aug.append(lbl)
    is_orig.append(False)

X_train_aug = np.array(X_train_aug, dtype=np.float32)
y_train_aug = np.array(y_train_aug, dtype=np.int64)
is_orig = np.array(is_orig)

print("2. Đang tính Phổ giá trị kỳ dị, Hạng ma trận và Góc chính giữa 2 hệ trục...")
X_train_centered = X_train - np.mean(X_train, axis=0)
X_train_aug_centered = X_train_aug - np.mean(X_train_aug, axis=0)

rank_orig = int(np.linalg.matrix_rank(X_train_centered))
rank_aug = int(np.linalg.matrix_rank(X_train_aug_centered))
n_aug, p = X_train_aug_centered.shape
print("-" * 55)
print(f"Kích thước tập train gốc (n x p): {X_train.shape[0]} x {p} | Rank = {rank_orig}")
print(f"Kích thước sau tăng cường (n x p): {n_aug} x {p} | Trần min(n-1, p) = {min(n_aug - 1, p)} | Rank = {rank_aug}")

_, S_orig, Vt_orig = np.linalg.svd(X_train_centered, full_matrices=False)
_, S_aug, Vt_aug = np.linalg.svd(X_train_aug_centered, full_matrices=False)

angle_top50 = goc_chinh(Vt_orig[:50], Vt_aug[:50])
print(f"Góc chính lớn nhất (top-50 PCA) trước vs sau tăng cường: {angle_top50:.2f} độ")

# Kiểm tra ảnh sinh thêm có làm lệch cụm K-Means trên tập gốc không
Z_orig_50 = X_train_centered @ Vt_orig[:50].T
Z_aug_50 = X_train_aug_centered @ Vt_aug[:50].T
ari_orig = adjusted_rand_score(y_train, KMeans(n_clusters=5, random_state=42, n_init=10).fit_predict(Z_orig_50))
preds_aug = KMeans(n_clusters=5, random_state=42, n_init=10).fit_predict(Z_aug_50)
ari_aug_on_orig = adjusted_rand_score(y_train, preds_aug[is_orig])
print(f"ARI trên tập train gốc (trước vs sau tăng cường): {ari_orig:.4f} vs {ari_aug_on_orig:.4f}")
print("-" * 55)

hinh_dir = BASE_DIR / "results" / "hinh"
hinh_dir.mkdir(parents=True, exist_ok=True)
plt.figure(figsize=(8, 5))
plt.plot(S_orig[:100], "b-", label=f"Gốc (n={X_train.shape[0]})", alpha=0.8)
plt.plot(S_aug[:100], "r--", label=f"Sau Tăng cường (n={X_train_aug.shape[0]})", alpha=0.8)
plt.title("Phổ giá trị kỳ dị trước và sau tăng cường (100 giá trị đầu tiên)")
plt.ylabel("Độ lớn giá trị kỳ dị")
plt.xlabel("Thành phần chính")
plt.legend()
plt.grid(True, linestyle=":")
plt.tight_layout()
plt.savefig(hinh_dir / "pho_gia_tri_ky_di.png")
plt.close()
