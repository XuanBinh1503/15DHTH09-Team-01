import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.cluster import KMeans
from sklearn.metrics import confusion_matrix

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
from models.giam_chieu import CustomPCA

# 1. ĐỌC DỮ LIỆU TỪ BỘ ĐỆM CHUẨN HÓA (.npz)
print("1. Đang đọc dữ liệu ảnh thời tiết từ data/data_weather.npz...")
data = np.load(BASE_DIR / "data" / "data_weather.npz", allow_pickle=True)
X = data["X"].astype(np.float64)
y = data["y"].astype(np.int64)
class_names = list(data["classes"])
valid_paths = [BASE_DIR / str(p) for p in data["filenames"]]

# 2. CHẠY PCA LẤY 12 THÀNH PHẦN
print("2. Đang chạy thuật toán PCA (Gram)...")
pca = CustomPCA(n_components=12)
pca.fit_gram(X)

# 3. VẼ 12 THÀNH PHẦN CHÍNH
print("3. Đang vẽ 12 Thành phần chính...")
hinh_dir = BASE_DIR / "results" / "hinh"
hinh_dir.mkdir(parents=True, exist_ok=True)

fig, axes = plt.subplots(3, 4, figsize=(12, 9))
for i, ax in enumerate(axes.flat):
    pc = pca.components_[i].reshape(64, 64, 3)
    pc_normalized = (pc - np.min(pc)) / (np.max(pc) - np.min(pc) + 1e-12)
    ax.imshow(pc_normalized)
    ax.set_title(f"Thành phần {i + 1}")
    ax.axis("off")

plt.tight_layout()
plt.savefig(hinh_dir / "pca_12_thanh_phan.png")
plt.close(fig)

print("4. Đang trích xuất 9 ảnh đại diện (đã lọc trùng pixel) cho 12 trục...")
Z = pca.transform(X)

for j in range(12):
    pc_scores = Z[:, j]
    sorted_indices = np.argsort(pc_scores)[::-1]

    top9_indices = []
    selected_pixels = []
    for idx in sorted_indices:
        candidate_pixels = X[idx]
        is_duplicate = any(np.mean((candidate_pixels - sel) ** 2) < (1000.0 / (255.0 ** 2)) for sel in selected_pixels)
        if not is_duplicate:
            selected_pixels.append(candidate_pixels)
            top9_indices.append(idx)
        if len(top9_indices) == 9:
            break

    folder_truc = hinh_dir / f"TRUC_{j + 1}"
    folder_truc.mkdir(parents=True, exist_ok=True)

    fig2, axes2 = plt.subplots(3, 3, figsize=(9, 9))
    fig2.suptitle(f"9 ảnh có tọa độ chiếu lớn nhất trên PC{j + 1}", fontsize=16)

    for i, ax in enumerate(axes2.flat):
        idx = top9_indices[i]
        img = Image.open(valid_paths[idx]).convert("RGB").resize((64, 64), Image.Resampling.LANCZOS)
        img.save(folder_truc / f"top_{i + 1}_diem_{pc_scores[idx]:.2f}.png")
        ax.imshow(img)
        ax.set_title(f"Điểm chiếu: {pc_scores[idx]:.2f}")
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(folder_truc / f"luoi_9_anh_PC{j + 1}.png")
    plt.close(fig2)
    print(f"   -> Đã lưu xong Trục {j + 1}")

# 5. VẼ BIỂU ĐỒ BASELINE (TỪ CSV)
res_dir = BASE_DIR / "results"
try:
    df = pd.read_csv(res_dir / "baseline.csv")
    grouped = df.groupby("Model").agg({"ARI": ["mean", "std"], "NMI": ["mean", "std"]}).reset_index()
    model_order = ["Random", "KMeans_Raw", "KMeans_Manual", "KMeans_HSV", "Logistic_Reg"]
    model_order = [m for m in model_order if m in grouped["Model"].values]
    grouped["Model"] = pd.Categorical(grouped["Model"], categories=model_order, ordered=True)
    grouped = grouped.sort_values("Model")

    models = grouped["Model"].tolist()
    x = np.arange(len(models))
    width = 0.35

    fig3, ax3 = plt.subplots(figsize=(9, 6))
    ax3.bar(x - width / 2, grouped[("ARI", "mean")].values, width, yerr=grouped[("ARI", "std")].values,
            label="ARI", capsize=5, color="#4C72B0", edgecolor="black", zorder=3)
    ax3.bar(x + width / 2, grouped[("NMI", "mean")].values, width, yerr=grouped[("NMI", "std")].values,
            label="NMI", capsize=5, color="#DD8452", edgecolor="black", zorder=3)
    ax3.set_ylabel("Điểm số (Score)", fontsize=12)
    ax3.set_title("So sánh ARI và NMI của các mô hình đối chứng", fontsize=14, pad=15)
    ax3.set_xticks(x)
    ax3.set_xticklabels(models, fontsize=11)
    ax3.legend(fontsize=11)
    ax3.grid(axis="y", linestyle="--", alpha=0.7, zorder=0)
    ax3.axhline(0, color="black", linewidth=1, zorder=1)
    plt.tight_layout()
    plt.savefig(hinh_dir / "baseline_ari_nmi.png", dpi=300)
    plt.close(fig3)
    print("=> Đã lưu biểu đồ Baseline tại 'results/hinh/baseline_ari_nmi.png'")
except FileNotFoundError:
    print("Lỗi: Không tìm thấy file 'results/baseline.csv'.")

# 6. VẼ ĐỒ THỊ ĐƯỜNG ĐÁNH GIÁ K-MEANS TRÊN PCA
print("\n6. Đang vẽ biểu đồ đường ARI và Silhouette theo số chiều PCA...")
try:
    df_pca = pd.read_csv(res_dir / "quet_k_pca.csv")
    fig4, ax4 = plt.subplots(figsize=(9, 5))
    ax4.plot(df_pca["K_PCA"], df_pca["ARI"], "bo-", label="ARI")
    ax4.set_xlabel("Số chiều giảm (K)")
    ax4.set_ylabel("Chỉ số ARI", color="b")
    ax4.tick_params(axis="y", labelcolor="b")
    ax4.set_xscale("log")

    ax5 = ax4.twinx()
    ax5.plot(df_pca["K_PCA"], df_pca["Silhouette"], "rs-", label="Silhouette")
    ax5.set_ylabel("Silhouette Score", color="r")
    ax5.tick_params(axis="y", labelcolor="r")

    plt.title("Biến thiên ARI và Silhouette theo số chiều PCA")
    fig4.tight_layout()
    plt.savefig(hinh_dir / "do_thi_quet_k_pca.png")
    plt.close(fig4)
    print("   -> Đã lưu biểu đồ PCA tại 'results/hinh/do_thi_quet_k_pca.png'")
except FileNotFoundError:
    print("   -> Lỗi: Không tìm thấy file 'results/quet_k_pca.csv'.")

# 7. VẼ HEATMAP MA TRẬN NHẦM LẪN (MỐC K=50)
print("\n7. Đang vẽ Ma trận nhầm lẫn dạng Heatmap (mốc K=50)...")
pca_50 = CustomPCA(n_components=50)
pca_50.fit_gram(X)
Z_50 = pca_50.transform(X)
preds = KMeans(n_clusters=5, random_state=2026, n_init=10).fit_predict(Z_50)
cm = confusion_matrix(y, preds)

fig6, ax6 = plt.subplots(figsize=(7, 5))
im6 = ax6.imshow(cm, cmap="Blues")
fig6.colorbar(im6, ax=ax6)
ax6.set_xticks(np.arange(len(class_names)), labels=class_names)
ax6.set_yticks(np.arange(len(class_names)), labels=class_names)
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        ax6.text(j, i, str(cm[i, j]), ha="center", va="center",
                 color="white" if cm[i, j] > cm.max() / 2 else "black")
ax6.set_title("Ma Trận Nhầm Lẫn (Heatmap) - PCA K=50")
ax6.set_ylabel("Nhãn Thực Tế")
ax6.set_xlabel("Nhãn Phân Cụm")
plt.tight_layout()
plt.savefig(hinh_dir / "heatmap_pca_k50.png")
plt.close(fig6)
print("   -> Đã lưu Heatmap tại 'results/hinh/heatmap_pca_k50.png'")
