import os
import sys
from pathlib import Path
import numpy as np
from PIL import Image

# Đảm bảo UTF-8 trên Windows console
if sys.platform.startswith("win"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

# ----------------- CẤU HÌNH HỆ THỐNG -----------------
TARGET_CLASSES = ["cloudy", "foggy", "rainy", "shine", "sunrise"]

# Ánh xạ tên thư mục linh hoạt (hỗ trợ cả các biến thể phổ biến)
CLASS_ALIASES = {
    "cloudy": ["cloudy", "clouds", "cloud"],
    "foggy": ["foggy", "fog", "smog"],
    "rainy": ["rainy", "rain"],
    "shine": ["shine", "sunny", "sun", "clear"],
    "sunrise": ["sunrise", "sunset"]
}

# Mốc tham chiếu lý thuyết theo phân bố phổ biến của bộ 1.530 ảnh
REFERENCE_COUNTS = {
    "cloudy": 300,
    "foggy": 300,
    "rainy": 330,
    "shine": 250,
    "sunrise": 350
}
TOTAL_REFERENCE = 1530

IMG_SIZE = (64, 64)
NUM_FEATURES = 64 * 64 * 3  # 12.288 chiều
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".ppm", ".tiff"}
IGNORE_FILENAMES = {".ds_store", "thumbs.db", "desktop.ini", ".gitkeep"}


def locate_class_dir(raw_dir: Path, class_name: str) -> Path:
    """Tìm thư mục lớp ảnh thực tế theo tên chuẩn hoặc alias."""
    for alias in CLASS_ALIASES.get(class_name, [class_name]):
        candidate = raw_dir / alias
        if candidate.is_dir():
            return candidate
    # Mặc định tạo hoặc trỏ về tên chuẩn
    default_dir = raw_dir / class_name
    default_dir.mkdir(parents=True, exist_ok=True)
    return default_dir


def load_and_preprocess_dataset(data_dir=None, output_npz=None):
    """
    Nạp 5 lớp ảnh thời tiết, kiểm tra tính toàn vẹn, tiền xử lý và lưu bộ đệm .npz.
    """
    base_dir = Path(__file__).resolve().parent
    raw_dir = Path(data_dir) if data_dir else (base_dir / "raw")
    output_path = Path(output_npz) if output_npz else (base_dir / "weather_data_64x64.npz")

    raw_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 86)
    print("      QUY TRÌNH NẠP & TIỀN XỬ LÝ DỮ LIỆU ĐỀ TÀI DA-08: MULTI-CLASS WEATHER")
    print("=" * 86)
    print(f"[*] Thư mục nguồn (data/raw): {raw_dir}")
    print(f"[*] Kích thước chuẩn hóa   : {IMG_SIZE[0]}x{IMG_SIZE[1]} RGB -> {NUM_FEATURES:,} đặc trưng (float32 [0, 1])")
    print(f"[*] File bộ đệm đích (.npz) : {output_path}")
    print("-" * 86)

    inventory = {}
    all_features = []
    all_labels = []
    all_filenames = []

    for label_idx, class_name in enumerate(TARGET_CLASSES):
        class_folder = locate_class_dir(raw_dir, class_name)
        
        # Thu thập các file ảnh hợp lệ trong thư mục lớp
        candidate_files = []
        for file_path in class_folder.iterdir():
            if file_path.is_file():
                if file_path.name.lower() in IGNORE_FILENAMES or file_path.name.startswith("."):
                    continue
                if file_path.suffix.lower() in VALID_EXTENSIONS:
                    candidate_files.append(file_path)

        # Fallback: kiểm tra nếu ảnh nằm phẳng ngay trong data/raw/ dạng class_name*.jpg
        if not candidate_files:
            for file_path in raw_dir.iterdir():
                if file_path.is_file() and file_path.suffix.lower() in VALID_EXTENSIONS:
                    fname_lower = file_path.stem.lower()
                    if any(alias in fname_lower for alias in CLASS_ALIASES.get(class_name, [class_name])):
                        candidate_files.append(file_path)

        valid_count = 0
        corrupt_count = 0

        for fpath in candidate_files:
            # 1. Kiểm tra tính toàn vẹn file ảnh bằng Image.verify()
            try:
                with Image.open(fpath) as img:
                    img.verify()
            except Exception:
                corrupt_count += 1
                continue

            # 2. Mở lại ảnh để trích xuất ma trận điểm ảnh (Pillow yêu cầu reopen sau verify)
            try:
                with Image.open(fpath) as img:
                    img_rgb = img.convert("RGB")
                    img_resized = img_rgb.resize(IMG_SIZE, Image.Resampling.LANCZOS)
                    # Chuẩn hóa về [0, 1] kiểu float32
                    arr = np.asarray(img_resized, dtype=np.float32) / 255.0
                    # Flatten thành vector 1D 12.288 chiều
                    flattened = arr.reshape(-1)

                    if flattened.shape[0] == NUM_FEATURES:
                        all_features.append(flattened)
                        all_labels.append(label_idx)
                        all_filenames.append(str(fpath.relative_to(base_dir)))
                        valid_count += 1
                    else:
                        corrupt_count += 1
            except Exception:
                corrupt_count += 1

        inventory[class_name] = {
            "valid": valid_count,
            "corrupt": corrupt_count,
            "ref": REFERENCE_COUNTS.get(class_name, 0),
            "folder": str(class_folder.name)
        }

    # 3. Tạo các mảng NumPy tổng hợp
    if all_features:
        X = np.vstack(all_features).astype(np.float32)
        y = np.array(all_labels, dtype=np.int64)
        filenames = np.array(all_filenames)
    else:
        X = np.empty((0, NUM_FEATURES), dtype=np.float32)
        y = np.empty((0,), dtype=np.int64)
        filenames = np.empty((0,), dtype=str)

    classes_arr = np.array(TARGET_CLASSES)

    # 4. Lưu bộ đệm nén .npz
    np.savez_compressed(
        output_path,
        X=X,
        y=y,
        classes=classes_arr,
        filenames=filenames
    )

    file_size_kb = output_path.stat().st_size / 1024 if output_path.exists() else 0

    # 5. In bảng kiểm kê trung thực ra terminal
    print_inventory_table(inventory, X, y, output_path, file_size_kb)

    return X, y, inventory


def print_inventory_table(inventory, X, y, output_path, file_size_kb):
    print("\n" + "=" * 86)
    print("          BẢNG KIỂM KÊ TRUNG THỰC DỮ LIỆU ĐẦU VÀO (DATA INVENTORY)")
    print("=" * 86)
    header = (
        f"{'STT':^5} | {'Lớp ảnh (Class)':^15} | {'Số ảnh hợp lệ':^14} | "
        f"{'File hỏng/bỏ':^13} | {'Mốc tham chiếu':^15} | {'Tỷ lệ đạt':^10}"
    )
    print(header)
    print("-" * 86)

    total_valid = 0
    total_corrupt = 0
    total_ref = 0

    for idx, (c_name, stats) in enumerate(inventory.items(), start=1):
        v = stats["valid"]
        c = stats["corrupt"]
        r = stats["ref"]
        total_valid += v
        total_corrupt += c
        total_ref += r

        pct = (v / r * 100) if r > 0 else 0.0
        pct_str = f"{pct:.1f}%" if r > 0 else "N/A"

        row = (
            f"{idx:^5} | {c_name:<15} | {v:>14,} | "
            f"{c:>13,} | {r:>15,} | {pct_str:>10}"
        )
        print(row)

    print("=" * 86)
    overall_pct = (total_valid / TOTAL_REFERENCE * 100) if TOTAL_REFERENCE > 0 else 0.0
    summary_row = (
        f"{'TỔNG':^5} | {'5 Lớp Thời Tiết':<15} | {total_valid:>14,} | "
        f"{total_corrupt:>13,} | {TOTAL_REFERENCE:>15,} | {overall_pct:>9.1f}%"
    )
    print(summary_row)
    print("=" * 86)

    # Chi tiết kỹ thuật của tensor
    print(f"\n[*] THÔNG SỐ TẬP DỮ LIỆU ĐÃ NẠP:")
    print(f"  • Kích thước ma trận đặc trưng X : {X.shape} (N={X.shape[0]:,}, Chiều={X.shape[1]:,})")
    print(f"  • Kích thước vector nhãn y       : {y.shape} (Kiểu: {y.dtype})")
    print(f"  • Kiểu dữ liệu điểm ảnh          : float32, chuẩn hóa trong đoạn [0.0, 1.0]")
    print(f"  • File bộ đệm nén (.npz)         : {output_path.name} ({file_size_kb:,.2f} KB)")

    if total_valid == 0:
        print("\n[!] CHÚ Ý: Chưa tìm thấy file ảnh thực tế trong các thư mục `data/raw/`.")
        print(f"    -> Đã tạo sẵn 5 thư mục con chuẩn: {', '.join(TARGET_CLASSES)}")
        print("    -> Bạn hãy sao chép các ảnh tương ứng vào từng thư mục trên rồi chạy lại script này.")
    elif total_valid < TOTAL_REFERENCE:
        print(f"\n[i] GHI CHÚ ĐỐI CHIẾU: Hiện có {total_valid:,} ảnh hợp lệ so với mốc lý thuyết ~{TOTAL_REFERENCE:,} ảnh.")
        print(f"    Độ bao phủ đạt {overall_pct:.1f}%. Mô hình hoàn toàn có thể bắt đầu huấn luyện ngay trên tập này.")
    else:
        print(f"\n[+] TẬP DỮ LIỆU ĐẦY ĐỦ: Đã nạp thành công {total_valid:,} ảnh (đạt {overall_pct:.1f}% mốc tham chiếu).")


if __name__ == "__main__":
    load_and_preprocess_dataset()
