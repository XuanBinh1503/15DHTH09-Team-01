# 15DHTH09-Team 01 — Tổng hợp Bài nộp Học phần Học máy (Machine Learning)

> **Lưu ý tên repo:** Theo yêu cầu đặt tên `15DHTH09-Team XY` (nhóm 01). Vì GitHub không hỗ trợ dấu cách trong URL, tên repo trên GitHub được hiển thị là `15DHTH09-Team-01`.  
> **Trường:** Đại học Công Thương TP. Hồ Chí Minh (HUIT) — Khoa Công nghệ Thông tin  
> **Lớp học phần:** `15DHTH09` | **Học kỳ:** HK1, 2026–2027 | **Nhóm:** Team 01

---

## 👥 Thành viên nhóm

| STT | Họ và tên | MSSV | Vai trò | Bài tập cá nhân (`01_BaiTapCaNhan/`) |
| :---: | :--- | :---: | :--- | :--- |
| 1 | **Nguyễn Xuân Bình** | `2001230059` | Nhóm trưởng | [`HocMay_BTCN_2001230059/`](./01_BaiTapCaNhan/HocMay_BTCN_2001230059/) (`.ipynb`, `.pdf`, `.csv`) |
| 2 | **Phạm Quốc Ân** | `2045240006` | Thư ký & Kỹ sư ML | [`HocMay_BTCN_2045240006/`](./01_BaiTapCaNhan/HocMay_BTCN_2045240006/) (`.ipynb`, `.pdf`, `.csv`) |
| 3 | **Quán Trần Tuyết Anh** | `2045240013` | Kỹ sư Dữ liệu & EDA | [`HocMay_BTCN_2045240013/`](./01_BaiTapCaNhan/HocMay_BTCN_2045240013/) (`.py`, `.docx`, `.pdf`, `.csv`, `.json`, `figures_2045240013/`) |
| 4 | **Nguyễn Trần Thiên Nhân** | `2001240324` | Kỹ sư Đánh giá & App | [`HocMay_BTCN_2001240324/`](./01_BaiTapCaNhan/HocMay_BTCN_2001240324/) (`.py`, `.pdf`, `.csv`) |

---

## 🗂️ Cấu trúc tổng thể Repository

```text
15DHTH09-Team-01/
├── README.md
├── .gitignore
│
├── 01_BaiTapCaNhan/                 # Bài tập cá nhân đủ 4/4 thành viên (đã giải nén xem trực tiếp)
│   ├── HocMay_BTCN_2001230059/      # Nguyễn Xuân Bình
│   ├── HocMay_BTCN_2001240324/      # Nguyễn Trần Thiên Nhân
│   ├── HocMay_BTCN_2045240006/      # Phạm Quốc Ân
│   └── HocMay_BTCN_2045240013/      # Quán Trần Tuyết Anh
│
├── 02_BaiTapNhom/                   # Bài tập nhóm — Đề tài N07: waveform-5000
│   ├── baocao.pdf                   # Báo cáo tổng hợp 20 trang (đủ 5 phần A–E + khai báo AI)
│   ├── bien_ban_hop.pdf             # Gộp 2 biên bản họp nhóm (4 trang)
│   ├── phan_cong.xlsx               # Bảng phân công nhiệm vụ & tiến độ (đã hoàn thành)
│   ├── TomTatNoiDungN07_TaiLieuBaiTapNhom.docx
│   └── ma_nguon/                    # Mã nguồn sạch + requirements.txt (data, models, analysis, experiments, tests, results)
│
├── 03_GiaiDoan1/                    # Đồ án Giai đoạn 1 (Humanoid Gym / Sim2Sim - HR07)
│   ├── BaoCao_va_Slide/             # Báo cáo (.docx/.pdf), Slide, biên bản họp, phân công, kịch bản, bài báo gốc
│   ├── MaNguon_va_Log/              # Mã nguồn, nhật ký cài đặt, terminal log, bằng chứng (Chặng 1–3)
│   └── Videos/
│       ├── XemTrucTiep/             # Các video <= 100 MB (xem/tải trực tiếp)
│       └── Split_Tren100MB/         # Các video > 100 MB đã cắt 85 MB/part (.zip.001...)
│
└── 04_BaoCaoCuoiKi/                 # Đồ án Cuối kỳ (Đề tài DA-08: Phân loại 5 kiểu thời tiết - PCA & K-Means)
    ├── BaoCao_va_Slide/             # Báo cáo cuối (.pdf & _da_sua.docx), Slide (.pdf & .pptx)
    ├── SourceCode/                  # Mã nguồn sạch (xem hướng dẫn chạy tại SourceCode/README.md)
    └── Videos/
        ├── XemTrucTiep/             # Video demo <= 100 MB
        └── Split_Tren100MB/         # Video thuyết trình cuối kỳ > 100 MB đã cắt 85 MB/part
```

---

## 🎬 Tổng hợp Video (đã tách riêng & khử trùng)

> **Lưu ý:** GitHub giới hạn tối đa **100 MB / file**, nên các video ≤ 100 MB được đặt riêng trong `XemTrucTiep/` để xem/tải ngay; các video > 100 MB được cắt thành các phần **85 MB** (định dạng `ZIP Stored` chuẩn 7-Zip/WinRAR) trong `Split_Tren100MB/`.

### 1. Video xem / tải trực tiếp (≤ 100 MB)

| Giai đoạn | File video | Dung lượng |
| :--- | :--- | :---: |
| **Giai đoạn 1** | [`DemoThuyetTrinh_GiaiDoan01.mp4`](./03_GiaiDoan1/Videos/XemTrucTiep/DemoThuyetTrinh_GiaiDoan01.mp4) | 19.97 MB |
| **Giai đoạn 1** | [`demo_sim2sim_baseline.mp4`](./03_GiaiDoan1/Videos/XemTrucTiep/demo_sim2sim_baseline.mp4) | 21.79 MB |
| **Giai đoạn 1** | [`demo_v4_robot_van_dong.mp4`](./03_GiaiDoan1/Videos/XemTrucTiep/demo_v4_robot_van_dong.mp4) | 2.69 MB |
| **Cuối kỳ** | [`DemoThuyetTrinhCuoiKy_Nhom01.mp4`](./04_BaoCaoCuoiKi/Videos/XemTrucTiep/DemoThuyetTrinhCuoiKy_Nhom01.mp4) | 38.86 MB |

### 2. Video dung lượng lớn (> 100 MB — đã split 85 MB/part)

| Giai đoạn | Tên archive trong `Split_Tren100MB/` | Dung lượng gốc | Số part | Ghi chú trùng lặp đã lược bỏ |
| :--- | :--- | :---: | :---: | :--- |
| **Giai đoạn 1** | `ThuyetTrinhGiaiDoan01.zip.001` – `.014` | 1,112.27 MB | 14 | Video thuyết trình GĐ1 đầy đủ |
| **Giai đoạn 1** | `demo_canh_A.zip.001` – `.003` | 175.27 MB | 3 | Trùng với `demo Cảnh A.mp4` |
| **Giai đoạn 1** | `demo_v4_robot_van_dong_goc.zip.001` – `.005` | 366.39 MB | 5 | Đổi tên không dấu từ `Robot vận động ( gốc ).mp4` |
| **Giai đoạn 1** | `demo_v5_sim2sim_mass_minus20.zip.001` – `.005` | 382.42 MB | 5 | Trùng với `sim2sim -20%.mp4` |
| **Giai đoạn 1** | `demo_v5_sim2sim_mass_plus20.zip.001` – `.005` | 420.37 MB | 5 | Trùng với `sim2sim +20%.mp4` |
| **Cuối kỳ** | `ThuyetTrinhCuoiKy_Nhom01.zip.001` – `.005` | 390.84 MB | 5 | Video thuyết trình cuối kỳ đầy đủ |

* **Link xem trực tiếp bản gốc (Google Drive / YouTube — tùy chọn):** *(Điền link sau khi upload nếu cần)*

### 3. Hướng dẫn giải nén video split
1. Tải **đầy đủ tất cả các part** của video cần xem (ví dụ từ `.zip.001` đến `.zip.005`) về **cùng một thư mục**.
2. Dùng **7-Zip** hoặc **WinRAR**, chuột phải vào file có đuôi **`.zip.001`** → chọn **Extract Here** (hoặc *Extract to...*).
3. Công cụ sẽ tự động ghép tất cả các part và xuất ra file `.mp4` gốc nguyên vẹn.

---

## 🔗 Liên kết nhanh tới báo cáo & mã nguồn chính

* **Bài tập nhóm (N07 — `waveform-5000`):**
  * Báo cáo (20 trang): [`02_BaiTapNhom/baocao.pdf`](./02_BaiTapNhom/baocao.pdf)
  * Biên bản họp (4 trang): [`02_BaiTapNhom/bien_ban_hop.pdf`](./02_BaiTapNhom/bien_ban_hop.pdf)
  * Bảng phân công: [`02_BaiTapNhom/phan_cong.xlsx`](./02_BaiTapNhom/phan_cong.xlsx)
  * Mã nguồn: [`02_BaiTapNhom/ma_nguon/`](./02_BaiTapNhom/ma_nguon/)
* **Giai đoạn 1 (HR07):**
  * Báo cáo & Slide: [`03_GiaiDoan1/BaoCao_va_Slide/`](./03_GiaiDoan1/BaoCao_va_Slide/)
  * Mã nguồn & Log: [`03_GiaiDoan1/MaNguon_va_Log/`](./03_GiaiDoan1/MaNguon_va_Log/)
* **Cuối kỳ (DA-08 — PCA & K-Means trên ảnh thời tiết):**
  * Báo cáo & Slide: [`04_BaoCaoCuoiKi/BaoCao_va_Slide/`](./04_BaoCaoCuoiKi/BaoCao_va_Slide/)
  * Mã nguồn & Hướng dẫn chạy: [`04_BaoCaoCuoiKi/SourceCode/README.md`](./04_BaoCaoCuoiKi/SourceCode/README.md)

> **Lưu ý:**
> - *Phiếu đánh giá chéo* của bài tập nhóm được từng thành viên nộp riêng cho giảng viên (không công khai trên repo public).
> - Theo quy định học phần (và `.gitignore`), thư mục ảnh thô `data/raw/` và file cache `data/*.npz` của đồ án cuối kỳ không được đưa lên Git.
