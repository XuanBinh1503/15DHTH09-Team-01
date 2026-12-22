import sys
import os

# Thêm thư mục gốc vào sys.path để Python nhận diện các package trong dự án
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from data.nap import nap_du_lieu_waveform
from models.phan_lop import evaluate_and_save_cv, plot_and_save_validation_curve

if __name__ == "__main__":
    print("Đang nạp dữ liệu Waveform từ module data/nap.py...")
    X, y, d = nap_du_lieu_waveform()
    
    # Chuyển đổi DataFrame/Series thành ma trận numpy để tương thích tốt với scikit-learn
    X_val = X.values if hasattr(X, "values") else X
    y_val = y.values if hasattr(y, "values") else y

    print("Đang chạy kiểm định chéo Stratified 5-Fold CV và đo thời gian...")
    evaluate_and_save_cv(X_val, y_val)

    print("Đang vẽ và lưu đồ thị Validation Curve cho Random Forest...")
    plot_and_save_validation_curve(X_val, y_val)

    print("Hoàn tất toàn bộ tác vụ Chặng 3 thành công!")