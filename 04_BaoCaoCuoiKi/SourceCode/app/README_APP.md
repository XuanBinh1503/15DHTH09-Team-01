# Demo App DA-08 – Nhìn ảnh đoán trời

Web app FastAPI + HTML/CSS/JS thuần, Plotly.js, chạy offline sau khi cài thư viện.

## Chạy (từ thư mục gốc dự án)
```bash
.\.venv\Scripts\activate
python -m pip install -r requirements.txt
python app/main.py        # mở http://127.0.0.1:8000
```
(Nếu máy chặn `pip.exe` bằng Device Guard, luôn dùng `python -m pip`.) Lần đầu `main.py` tự chép `plotly.min.js` vào `app/static/vendor/`.
Bản `app/requirements.txt` chỉ là danh sách tối thiểu nếu muốn chạy tách riêng thư mục `app/`.

## Giao diện
- **Trang chủ**: giới thiệu 5 loại thời tiết và cách hoạt động.
- **Phân tích ảnh**: tải ảnh từ máy hoặc chọn ảnh có sẵn → loại thời tiết, % từng loại, lý do, bảng thông số, 6 ảnh giống nhất.
- **Chi tiết kỹ thuật (báo cáo)** – mục thu gọn ở thanh bên, chứa 6 màn: Tổng quan, EDA, Baseline & quét K, PCA, PCA + K-Means, Trần chiều & eigenvector (đồng hồ hạng ma trận, 12 eigenvector, ma trận nhầm lẫn).

## Mô hình phân tích ảnh
Ảnh → 64×64 → 50 thành phần PCA (Gram) + 12 đặc trưng màu/sáng/chi tiết + 48 đặc trưng Histogram HSV (16 khoang/kênh), cắt ngưỡng ngoại lai `±3,0` → hồi quy logistic. Huấn luyện trên 1.200 ảnh, đúng 81,7% trên 300 ảnh kiểm tra (seed 42). `data/model.npz` đã huấn luyện sẵn; huấn luyện lại: `python app/huan_luyen.py data/data_weather.npz` (cần scikit-learn). Ảnh có sẵn lấy từ tập kiểm tra.

## Xử lý sự cố
Biểu đồ trống → thiếu `static/vendor/plotly.min.js`, chạy lại lệnh cài. Cổng 8000 bận → sửa `port=` cuối `main.py`.
