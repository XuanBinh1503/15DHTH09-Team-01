# ĐỒ ÁN MÔN HỌC MÁY (MACHINE LEARNING) - 15DHTH09
# ĐỀ TÀI DA-08: NHÌN ẢNH ĐOÁN TRỜI: PHÂN LOẠI NĂM KIỂU THỜI TIẾT
*(Giảm chiều PCA & Gom cụm K-Means trên tập ảnh thời tiết RGB)*

> **Khoa:** Công nghệ Thông tin – Trường Đại học Công Thương TP. Hồ Chí Minh (HUIT)  
> **Học phần:** Học máy (Machine Learning) | **Mã lớp học phần:** 15DHTH09 | **Học kỳ:** HK1, Năm học 2026–2027  
> **Nhóm thực hiện:** Nhóm 01  
> **Quy chuẩn kỹ thuật tái lập:** `random_state = 42` (và lặp nhiều seed kiểm chứng)  
> **Nguyên tắc kỹ thuật cốt lõi:** Tự lập trình thuật toán lõi bằng thuần **NumPy** (`KMeansScratch`, `CustomPCA` qua SVD & Gram, `Silhouette`, `ARI`) & Đối chứng chuẩn mực bằng **Scikit-learn**.

---

## 👥 THÀNH VIÊN NHÓM VÀ PHÂN NHIỆM

| STT | Họ và tên | Vai trò trong nhóm | Trách nhiệm kỹ thuật chính | Bước phụ trách (B1 - B8) |
| :---: | :--- | :--- | :--- | :---: |
| 1 | **Nguyễn Xuân Bình** | **Trưởng nhóm** | Kiến trúc mã nguồn; Cài đặt thuật toán lõi thuần NumPy (`KMeansScratch`, `CustomPCA`, `do_do.py`); Tích hợp hệ thống. | **B3, B4, B8** |
| 2 | **Quốc Ân** | Thư ký & Kỹ sư ML | Thư ký biên bản; Thực nghiệm PCA qua Gram, khảo sát trần số chiều $\text{rank}(X_c) \le n-1$, đối chứng Scikit-learn. | **B5, B6** |
| 3 | **Tuyết Anh** | Kỹ sư Dữ liệu | Thu thập dataset; Kiểm tra toàn vẹn ảnh (`Image.verify()`); Tiền xử lý $64 \times 64$ `float32`; EDA; Biên soạn báo cáo. | **B1, B2** |
| 4 | **Thiên Nhân** | Kỹ sư Đánh giá & App | Trực quan hóa thành phần chính, ma trận nhầm lẫn, phân tích lỗi; Phát triển Web Demo App (FastAPI + Plotly). | **B7, B8** |

---

## 📁 SƠ ĐỒ CÂY THƯ MỤC DỰ ÁN

```text
BaoCaoCuoiKi/
├── data/                               # Nạp, kiểm kê & tiền xử lý dữ liệu
│   ├── raw/                            # Dữ liệu ảnh thô 5 lớp (không đưa lên Git)
│   │   ├── cloudy/                     # 300 ảnh nhiều mây
│   │   ├── foggy/                      # 300 ảnh sương mù
│   │   ├── rainy/                      # 300 ảnh trời mưa
│   │   ├── shine/                      # 250 ảnh trời nắng
│   │   └── sunrise/                    # 350 ảnh bình minh / hoàng hôn
│   ├── tien_xu_ly.py                   # Pipeline kiểm tra verify, resize 64x64 LANCZOS, lưu data_weather.npz
│   ├── nap.py                          # Script nạp & kiểm kê chi tiết bộ dữ liệu
│   └── data_weather.npz                # Bộ đệm nén (X: 1500x12288 float32 [0,1], y: 1500)
├── models/                             # Thuật toán lõi tự viết bằng thuần NumPy
│   ├── kmeans.py                       # KMeansScratch (K-Means++ & Lloyd)
│   ├── giam_chieu.py                   # CustomPCA (SVD truyền thống & Thủ thuật ma trận Gram XX^T)
│   └── do_do.py                        # Tính Silhouette Score & Adjusted Rand Index (ARI) thuần NumPy
├── experiments/                        # Kịch bản thực nghiệm & đối chứng
│   ├── chay.py                         # Quét k PCA, chạy K-Means 10 seed, lưu results/quet_k_pca.csv
│   ├── danh_gia_mo_hinh.py             # Baseline (Random, KMeans Raw, KMeans Manual, HSV, Logistic Reg) & quét K
│   ├── thuc_nghiem_pca.py              # Đo thời gian Covariance vs Gram, khảo sát hạng ma trận, phương sai tích lũy
│   └── tang_cuong_du_lieu.py           # Thí nghiệm mở rộng: tăng cường ảnh & phổ giá trị kỳ dị
├── analysis/                           # Phân tích khám phá & trực quan hóa báo cáo
│   ├── kham_pha.py                     # Xuất 6 biểu đồ EDA vào results/hinh/
│   └── ve_anh.py                       # Vẽ 12 thành phần chính, lưới 9 ảnh đại diện, baseline & heatmap
├── tests/                              # Kiểm thử đơn vị & đối chứng Scikit-learn
│   └── test_thuat_toan.py              # Kiểm chứng KMeansScratch, CustomPCA (SVD/Gram), Silhouette & ARI
├── results/                            # Bảng số liệu CSV & hình vẽ xuất ra
│   ├── hinh/                           # Các biểu đồ & lưới ảnh thành phần chính
│   ├── baseline.csv
│   ├── khao_sat_hang_matran.csv
│   ├── quet_k.csv
│   └── quet_k_pca.csv
├── app/                                # Ứng dụng Web Demo (FastAPI + HTML/CSS/JS + Plotly offline)
│   ├── main.py                         # Server FastAPI (đọc CSV từ results/, model từ app/data/)
│   ├── phan_tich.py                    # Trích đặc trưng & suy luận thuần NumPy cho trang Phân tích ảnh
│   ├── huan_luyen.py                   # Script huấn luyện bộ phân loại app/data/model.npz
│   ├── data/                           # model.npz, pca.json, confusion.json
│   ├── static/                         # Giao diện web & ảnh tĩnh
│   └── README_APP.md                   # Hướng dẫn riêng cho Demo App
├── tai_lieu_nhom/                      # Biên bản họp, phân công & tài liệu báo cáo các mục
├── requirements.txt                    # Thư viện chung cho toàn bộ dự án (nghiên cứu + web app)
├── .gitignore
└── README.md
```

---

## ⚡ HƯỚNG DẪN TÁI LẬP KẾT QUẢ TRÊN MÁY SẠCH

Chỉ cần thực hiện **3 bước** từ thư mục gốc của dự án:

```bash
# BƯỚC 1: Cài đặt thư viện phụ thuộc
python -m pip install -r requirements.txt

# BƯỚC 2: Tiền xử lý dữ liệu và chạy toàn bộ thực nghiệm PCA + K-Means + Baseline
python data/tien_xu_ly.py && python experiments/thuc_nghiem_pca.py && python experiments/danh_gia_mo_hinh.py && python experiments/chay.py

# BƯỚC 3: Sinh toàn bộ biểu đồ EDA, thành phần chính và báo cáo vào results/hinh/
python analysis/kham_pha.py && python analysis/ve_anh.py
```

### Kiểm thử thuật toán tự viết & Khởi chạy Web App:
```bash
# Chạy kiểm thử đối chứng với Scikit-learn
python tests/test_thuat_toan.py

# Khởi chạy ứng dụng web Demo (http://127.0.0.1:8000)
python app/main.py
```

---

## 📊 BẢNG KIỂM KÊ DỮ LIỆU THỰC TẾ (1.500 ẢNH)

| STT | Lớp thời tiết | Thư mục nguồn | Hợp lệ | File hỏng | Mốc tham chiếu (~1.530) | Độ lệch |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| 1 | **cloudy** (Nhiều mây) | `data/raw/cloudy/` | **300** | 0 | 300 | 0 |
| 2 | **foggy** (Sương mù) | `data/raw/foggy/` | **300** | 0 | 300 | 0 |
| 3 | **rainy** (Mưa) | `data/raw/rainy/` | **300** | 0 | 330 | -30 |
| 4 | **shine** (Nắng quang) | `data/raw/shine/` | **250** | 0 | 250 | 0 |
| 5 | **sunrise** (Bình minh) | `data/raw/sunrise/` | **350** | 0 | 350 | 0 |
| **TỔNG** | **5 Lớp** | `data/raw/` | **1.500** | **0** | **1.530** | **-30** |

* **Trần số chiều toán học:** Với $n = 1.500$ mẫu và $p = 64 \times 64 \times 3 = 12.288$ chiều, ma trận dữ liệu tâm hóa $X_c$ thỏa mãn $\text{rank}(X_c) \le \min(n - 1, p) = 1.499 \ll 12.288$.
* **Thủ thuật ma trận Gram:** Tính trị riêng trên ma trận Gram $K = X_c X_c^T \in \mathbb{R}^{1.500 \times 1.500}$ thay cho ma trận hiệp phương sai $12.288 \times 12.288$ giúp tiết kiệm RAM và tăng tốc vượt trội.

---

## 🗓️ TIẾN ĐỘ THỰC HIỆN (B1 – B8)

* [x] **B1–B2:** Thu thập, kiểm kê 1.500 ảnh (`Image.verify()`), tiền xử lý $64 \times 64$ `float32`, xuất 6 biểu đồ EDA.
* [x] **B3–B5:** Tự cài đặt `KMeansScratch` (K-Means++), `CustomPCA` (SVD & Gram), `Silhouette` & `ARI` thuần NumPy và kiểm thử đối chứng Scikit-learn.
* [x] **B6–B7:** Thực nghiệm trần số chiều, quét $k$ PCA, đối chiếu 3 baseline, trực quan hóa 12 thành phần chính & lưới 9 ảnh đại diện.
* [x] **B8:** Hoàn thiện Web Demo App (`app/main.py`) và bộ tài liệu báo cáo.
