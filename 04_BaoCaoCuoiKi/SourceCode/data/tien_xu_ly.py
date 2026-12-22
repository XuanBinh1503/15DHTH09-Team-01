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

TARGET_CLASSES = ["cloudy", "foggy", "rainy", "shine", "sunrise"]

CLASS_ALIASES = {
    "cloudy": ["cloudy", "clouds", "cloud"],
    "foggy": ["foggy", "fog", "smog"],
    "rainy": ["rainy", "rain"],
    "shine": ["shine", "sunny", "sun", "clear"],
    "sunrise": ["sunrise", "sunset"]
}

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
    for alias in CLASS_ALIASES.get(class_name, [class_name]):
        candidate = raw_dir / alias
        if candidate.is_dir():
            return candidate
    default_dir = raw_dir / class_name
    default_dir.mkdir(parents=True, exist_ok=True)
    return default_dir


def tien_xu_ly_du_lieu(data_dir=None, output_npz=None):
    base_dir = Path(__file__).resolve().parent.parent
    data_folder = base_dir / "data"
    raw_dir = Path(data_dir) if data_dir else (data_folder / "raw")
    output_path = Path(output_npz) if output_npz else (data_folder / "data_weather.npz")

    raw_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("      QUY TRÌNH TIỀN XỬ LÝ DỮ LIỆU ĐỀ TÀI DA-08 (K-MEANS / MULTI-CLASS)")
    print("=" * 80)
    print(f"[*] Thư mục nguồn (data/raw): {raw_dir}")
    print(f"[*] Kích thước chuẩn hóa   : {IMG_SIZE[0]}x{IMG_SIZE[1]} RGB -> {NUM_FEATURES:,} đặc trưng (float32 [0, 1])")
    print(f"[*] File bộ đệm đích (.npz) : {output_path}")
    print("-" * 80)

    inventory = {}
    all_features = []
    all_labels = []
    all_filenames = []

    for label_idx, class_name in enumerate(TARGET_CLASSES):
        class_folder = locate_class_dir(raw_dir, class_name)
        
        candidate_files = []
        for file_path in class_folder.iterdir():
            if file_path.is_file():
                if file_path.name.lower() in IGNORE_FILENAMES or file_path.name.startswith("."):
                    continue
                if file_path.suffix.lower() in VALID_EXTENSIONS:
                    candidate_files.append(file_path)

        if not candidate_files:
            for file_path in raw_dir.iterdir():
                if file_path.is_file() and file_path.suffix.lower() in VALID_EXTENSIONS:
                    fname_lower = file_path.stem.lower()
                    if any(alias in fname_lower for alias in CLASS_ALIASES.get(class_name, [class_name])):
                        candidate_files.append(file_path)

        valid_count = 0
        corrupt_count = 0

        for fpath in candidate_files:
            try:
                with Image.open(fpath) as img:
                    img.verify()
            except Exception:
                corrupt_count += 1
                continue

            try:
                with Image.open(fpath) as img:
                    img_rgb = img.convert("RGB")
                    img_resized = img_rgb.resize(IMG_SIZE, Image.Resampling.LANCZOS)
                    arr = np.asarray(img_resized, dtype=np.float32) / 255.0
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
            "ref": REFERENCE_COUNTS.get(class_name, 0)
        }

    if all_features:
        X = np.vstack(all_features).astype(np.float32)
        y = np.array(all_labels, dtype=np.int64)
        filenames = np.array(all_filenames)
    else:
        X = np.empty((0, NUM_FEATURES), dtype=np.float32)
        y = np.empty((0,), dtype=np.int64)
        filenames = np.empty((0,), dtype=str)

    classes_arr = np.array(TARGET_CLASSES)

    np.savez_compressed(
        output_path,
        X=X,
        y=y,
        classes=classes_arr,
        filenames=filenames
    )

    print(f"\n[+] Đã hoàn thành tiền xử lý!")
    print(f"  • Kích thước X: {X.shape}")
    print(f"  • Kích thước y: {y.shape}")
    print(f"  • Lưu tại    : {output_path}")

    return X, y, inventory


if __name__ == "__main__":
    tien_xu_ly_du_lieu()