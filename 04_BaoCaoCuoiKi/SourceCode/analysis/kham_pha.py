import os
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

def kham_pha_du_lieu(npz_path=None, output_dir=None):
    base_dir = Path(__file__).resolve().parent.parent
    npz_file = Path(npz_path) if npz_path else (base_dir / "data" / "data_weather.npz")
    out_dir = Path(output_dir) if output_dir else (base_dir / "results" / "hinh")
    out_dir.mkdir(parents=True, exist_ok=True)

    if not npz_file.exists():
        print(f"[!] File {npz_file} chưa tồn tại. Hãy chạy data/tien_xu_ly.py trước!")
        return

    data = np.load(npz_file)
    X = data["X"]
    y = data["y"]
    classes = data["classes"]

    print(f"[*] Đang thực hiện EDA cho {X.shape[0]} mẫu ảnh, 5 lớp thời tiết...")

    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')

    # 1. Biểu đồ 1: Phân bố số lượng ảnh giữa các lớp
    plt.figure(figsize=(8, 5))
    unique_labels, counts = np.unique(y, return_counts=True)
    bars = plt.bar([classes[i] for i in unique_labels], counts, color=['#4c72b0', '#55a868', '#c44e52', '#8172b0', '#ccb974'])
    plt.title("Biểu đồ 1: Phân bố số lượng mẫu theo 5 lớp thời tiết", fontsize=12, fontweight='bold')
    plt.xlabel("Lớp thời tiết")
    plt.ylabel("Số lượng ảnh")
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2.0, yval + 5, int(yval), ha='center', va='bottom')
    plt.tight_layout()
    plt.savefig(out_dir / "1_phan_bo_lop.png", dpi=300)
    plt.close()

    # 2. Biểu đồ 2: Cường độ sáng trung bình I = (R+G+B)/3
    plt.figure(figsize=(9, 5))
    X_img = X.reshape(-1, 64, 64, 3)
    I_mean = np.mean(X_img, axis=(1, 2, 3))

    for idx, c_name in enumerate(classes):
        mask = (y == idx)
        plt.hist(I_mean[mask], bins=25, alpha=0.5, label=c_name)
    plt.title("Biểu đồ 2: Phân bố cường độ sáng trung bình giữa các lớp", fontsize=12, fontweight='bold')
    plt.xlabel("Cường độ sáng I")
    plt.ylabel("Tần suất")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "2_cuong_do_sang.png", dpi=300)
    plt.close()

    # 3. Biểu đồ 3: Histogram phổ màu RGB trung bình
    plt.figure(figsize=(9, 5))
    colors = ['red', 'green', 'blue']
    for c_idx in range(3):
        channel_vals = X_img[:, :, :, c_idx].ravel()
        plt.hist(channel_vals, bins=50, color=colors[c_idx], alpha=0.4, label=f'Kênh {colors[c_idx].upper()}')
    plt.title("Biểu đồ 3: Biểu đồ Histogram phổ màu RGB của toàn bộ dữ liệu", fontsize=12, fontweight='bold')
    plt.xlabel("Giá trị điểm ảnh [0, 1]")
    plt.ylabel("Số điểm ảnh")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "3_histogram_rgb.png", dpi=300)
    plt.close()

    # 4. Biểu đồ 4: Hiển thị mẫu ảnh đại diện của 5 lớp
    fig, axes = plt.subplots(1, 5, figsize=(15, 3))
    for idx, c_name in enumerate(classes):
        sample_idx = np.where(y == idx)[0][0]
        axes[idx].imshow(X_img[sample_idx])
        axes[idx].set_title(c_name, fontsize=11, fontweight='bold')
        axes[idx].axis('off')
    plt.suptitle("Biểu đồ 4: Ảnh mẫu đại diện 5 lớp thời tiết (64x64 RGB)", fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(out_dir / "4_anh_mau_5_lop.png", dpi=300)
    plt.close()

    # 5. Biểu đồ 5: Tương quan giữa giá trị kênh R và kênh B
    plt.figure(figsize=(7, 6))
    R_means = np.mean(X_img[:, :, :, 0], axis=(1, 2))
    B_means = np.mean(X_img[:, :, :, 2], axis=(1, 2))
    scatter = plt.scatter(R_means, B_means, c=y, cmap='tab10', alpha=0.6, edgecolors='none')
    plt.title("Biểu đồ 5: Tương quan giữa Kênh Red và Kênh Blue trung bình", fontsize=12, fontweight='bold')
    plt.xlabel("Kênh Red trung bình")
    plt.ylabel("Kênh Blue trung bình")
    plt.colorbar(scatter, ticks=range(len(classes)), label="Lớp nhãn").ax.set_yticklabels(classes)
    plt.tight_layout()
    plt.savefig(out_dir / "5_tuong_quan_kenh_mau.png", dpi=300)
    plt.close()

    # 6. Biểu đồ 6: Boxplot độ lệch chuẩn độ sáng (Hỗ trợ cả 2 phiên bản Matplotlib)
    plt.figure(figsize=(8, 5))
    I_std = np.std(X_img, axis=(1, 2, 3))
    data_by_class = [I_std[y == idx] for idx in range(len(classes))]
    try:
        plt.boxplot(data_by_class, tick_labels=classes, patch_artist=True)
    except TypeError:
        plt.boxplot(data_by_class, labels=classes, patch_artist=True)
        
    plt.title("Biểu đồ 6: Độ lệch chuẩn độ sáng (Độ tương phản) theo từng lớp", fontsize=12, fontweight='bold')
    plt.xlabel("Lớp thời tiết")
    plt.ylabel("Độ lệch chuẩn độ sáng (Contrast)")
    plt.tight_layout()
    plt.savefig(out_dir / "6_boxplot_do_sang.png", dpi=300)
    plt.close()

    print(f"[+] Đã xuất đủ 6 biểu đồ EDA vào thư mục: {out_dir}")

if __name__ == "__main__":
    kham_pha_du_lieu()