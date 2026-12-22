# BÁO CÁO ĐỒ ÁN HỌC MÁY (MACHINE LEARNING)
## ĐỀ TÀI DA-08: NHÌN ẢNH ĐOÁN TRỜI: PHÂN LOẠI NĂM KIỂU THỜI TIẾT
**Mã học phần:** 15DHTH09 | **Học kỳ:** HK1, Năm học 2026–2027  
**Nhóm thực hiện:** Nhóm 01  
**Thành viên:** Nguyễn Xuân Bình (Trưởng nhóm), Quốc Ân, Tuyết Anh, Thiên Nhân  
**Quy chuẩn kỹ thuật tái lập:** `random_state = 42` | **Nền tảng lõi:** Thuần NumPy (Scratch) & Baseline Scikit-learn  

---

# MỤC 1. TỔNG QUAN BÀI TOÁN, CÂU HỎI NGHIÊN CỨU VÀ KIỂM KÊ DỮ LIỆU ĐẦU VÀO

## 1.1. Bối cảnh và Tính cấp thiết của Nhận diện Thời tiết Ngoại cảnh

Trong kỷ nguyên bùng nổ của thị giác máy tính và các hệ thống tự hành thông minh, việc cảm nhận và thấu hiểu môi trường ngoại cảnh theo thời gian thực đóng vai trò sống còn. Điều kiện thời tiết khí quyển (nắng gắt, mưa rào, sương mù dày đặc hay mây mù bao phủ) là tác nhân hàng đầu làm suy giảm nghiêm trọng độ tương phản, sai lệch màu sắc và suy hao tầm nhìn quang học của camera thu nhận.

Đề tài **DA-08. Nhìn ảnh đoán trời: phân loại năm kiểu thời tiết (Multi-class Weather Classification)** đặt mục tiêu nhận dạng tự động 5 trạng thái khí quyển phổ biến từ ảnh số chụp ngoài trời:
1. **Cloudy (Nhiều mây / U ám):** Bầu trời bị mây xám che phủ dày đặc, ánh sáng ban ngày bị tán xạ khuếch tán, độ tương phản chung thấp.
2. **Foggy (Sương mù):** Không khí chứa hạt nước li ti lơ lửng gây hiện tượng tán xạ Mie, làm mất chi tiết vi mô ở hậu cảnh và phủ một lớp sắc trắng đục đồng nhất.
3. **Rainy (Mưa):** Bầu trời u ám, xuất hiện các vệt nước mưa (rain streaks), bề mặt đường và vật thể có phản xạ gương ướt bóng (specular reflections).
4. **Shine (Nắng ráo / Trời quang):** Bầu trời xanh trong, độ rọi sáng cao, bóng đổ sắc nét với dải tương phản động rộng.
5. **Sunrise (Bình minh / Hoàng hôn):** Nguồn sáng mặt trời ở góc thấp sát đường chân trời, tán xạ Rayleigh tạo nên gam màu ấm áp rực rỡ đặc trưng (vàng cam, đỏ rực).

Bài toán phân loại 5 kiểu thời tiết này giải quyết các bài toán kỹ thuật thực tiễn cấp bách:
* **Hệ thống hỗ trợ lái xe nâng cao (ADAS) và Xe tự hành:** Kịp thời phát hiện đường ướt do mưa (`rainy`), tầm nhìn suy giảm nghiêm trọng do sương mù (`foggy`), hoặc tình trạng lóa camera do ánh sáng mặt trời chiếu trực diện (`sunrise` / `shine`) để tự động điều chỉnh tốc độ, duy trì cự ly an toàn và kích hoạt đèn sương mù hoặc cần gạt nước.
* **Hệ thống giám sát giao thông và an ninh thông minh (Smart Surveillance):** Tự động kích hoạt các thuật toán tiền xử lý thích ứng (Dehazing - khử sương mù, Deraining - khử vệt mưa, Contrast Enhancement - tăng cường tương phản) phù hợp với trạng thái thời tiết trước khi đưa vào module nhận diện biển số xe hay giám sát an ninh.
* **Năng lượng tái tạo và Nông nghiệp chuẩn xác:** Dự báo công suất phát điện tức thời của các trạm điện mặt trời dựa trên mật độ mây (`cloudy`) và mức độ quang đãng (`shine`), đồng thời điều tiết hệ thống tưới tiêu và chiếu sáng tự động trong nông nghiệp công nghệ cao.

---

## 1.2. Hai Câu hỏi Nghiên cứu Cốt lõi về Cấu trúc Độ sáng và Màu sắc

Để giải quyết bài toán phân loại 5 kiểu thời tiết mà không lệ thuộc vào các mạng nơ-ron học sâu đóng kín (black-box), nhóm tập trung khai thác bản chất vật lý quang học và đại số tuyến tính của ảnh thông qua hai câu hỏi nghiên cứu cốt lõi:

### Câu hỏi Nghiên cứu 1 (Cường độ sáng trung bình và Phân bố tương phản động):
> *Liệu cường độ sáng trung bình $I = \frac{1}{3}(R + G + B)$ và độ lệch chuẩn độ sáng $\sigma_I$ có tạo ra ranh giới phân tách thống kê đủ mạnh giữa nhóm thời tiết năng lượng cao (`shine`, `sunrise`) và nhóm thời tiết tán xạ năng lượng thấp (`cloudy`, `foggy`, `rainy`) hay không?*

* **Cơ sở phân tích:** Ở các ảnh chụp `shine`, phân bố điểm ảnh có xu hướng lệch mạnh về dải giá trị cao $[0.7, 1.0]$ với phương sai lớn do sự chênh lệch gắt giữa vùng sáng trực tiếp và bóng râm. Trong khi đó, ảnh `foggy` và `cloudy` chịu sự khuếch tán ánh sáng đồng đều của khí quyển, khiến biểu đồ histogram độ sáng tập trung hẹp trong khoảng trung tính $[0.35, 0.65]$ với phương sai cực tiểu.
* **Mục tiêu kiểm chứng:** Xác định xem một siêu phẳng tuyến tính trong không gian độ sáng có thể phân tách nhị phân thành công hai nhóm này trước khi thực hiện phân loại chi tiết 5 lớp hay không.

### Câu hỏi Nghiên cứu 2 (Cấu trúc không gian màu sắc và Bài toán "Đồng sắc dị lớp"):
> *Các tỷ lệ sắc thái màu trong không gian RGB (sắc đỏ-vàng $R$ áp đảo ở chân trời `sunrise`, sắc xanh lam $B$ của bầu trời quang đãng `shine`, và trạng thái xám đơn sắc $R \approx G \approx B$ của `foggy` và `cloudy`) phản ánh như thế nào qua vector đặc trưng $12.288$ chiều, và làm thế nào để giải quyết thách thức "Đồng sắc dị lớp" (Inter-class Similarity)?*

* **Thách thức kỹ thuật:** Giữa ảnh sương mù (`foggy`) và ảnh nhiều mây (`cloudy`) tồn tại sự tương đồng phổ màu rất lớn: cả hai đều có độ bão hòa màu thấp (low saturation) và phổ màu nghiêng về sắc xám trắng. Tương tự, cảnh mưa (`rainy`) và cảnh u ám (`cloudy`) có cùng dải sáng tối trung bình. 
* **Mục tiêu kiểm chứng:** Kiểm tra liệu việc bảo toàn toàn bộ $12.288$ chiều hay giảm chiều bằng PCA có giữ được cấu trúc phân tách giữa các kiểu thời tiết khi gom cụm K-Means không, hay độ sáng/màu sắc chủ đạo mới là yếu tố chi phối mạnh nhất.

---

## 1.3. Cơ sở Đại số Tuyến tính: Định lý Trần Số Chiều Toán học (Intrinsic Dimensionality Ceiling)

### 1.3.1. Thiết lập Không gian Vector Đặc trưng

Trong pipeline chuẩn hóa của đề tài:
* Mỗi ảnh được chuẩn hóa kích thước về $64 \times 64$ pixels trên $3$ kênh màu RGB.
* Giá trị mỗi điểm ảnh được chuẩn hóa về kiểu số thực `float32` trong đoạn $[0.0, 1.0]$.
* Ảnh được duỗi phẳng (flatten) thành một vector hàng $x_i \in \mathbb{R}^p$ với số chiều đặc trưng:
  $$p = 64 \times 64 \times 3 = 12.288 \text{ đặc trưng}$$
* Toàn bộ tập dữ liệu gồm $n = 1.500$ ảnh quan sát hợp lệ được biểu diễn bằng ma trận dữ liệu:
  $$X = \begin{bmatrix} x_1^T \\ x_2^T \\ \vdots \\ x_n^T \end{bmatrix} \in \mathbb{R}^{n \times p} = \mathbb{R}^{1.500 \times 12.288}$$

Vector kỳ vọng trung bình (mean vector) của tập dữ liệu:
$$\mu = \frac{1}{n} \sum_{i=1}^n x_i \in \mathbb{R}^{12.288}$$

Ma trận dữ liệu tâm hóa (Centered Data Matrix) $X_c$:
$$X_c = X - \mathbf{1}_n \mu^T = \begin{bmatrix} (x_1 - \mu)^T \\ (x_2 - \mu)^T \\ \vdots \\ (x_n - \mu)^T \end{bmatrix} \in \mathbb{R}^{1.500 \times 12.288}$$
với $\mathbf{1}_n = [1, 1, \dots, 1]^T \in \mathbb{R}^{1.500}$.

---

### 1.3.2. Phát biểu và Chứng minh Định lý Trần Số Chiều

> **ĐỊNH LÝ (Trần số chiều nội tại của ma trận dữ liệu tâm hóa):**  
> Cho ma trận dữ liệu tâm hóa $X_c \in \mathbb{R}^{n \times p}$ xây dựng từ $n$ mẫu quan sát trong không gian $p$ chiều. Khi số chiều không gian đặc trưng lớn hơn số lượng mẫu quan sát ($p > n$), hạng của ma trận (rank) bị chặn trên tuyệt đối bởi:
> $$\text{rank}(X_c) \le \min(n - 1, \; p)$$
> Với tập dữ liệu thực tế đề tài DA-08 gồm $n = 1.500$ mẫu ảnh và $p = 12.288$ chiều, trần số chiều toán học nội tại thỏa mãn:
> $$\text{rank}(X_c) \le \min(1.500 - 1, \; 12.288) = \min(1.499, \; 12.288) = 1.499$$

**Chứng minh chặt chẽ:**

1. Theo cách xây dựng ma trận tâm hóa, tổng tất cả các vector hàng của $X_c$ triệt tiêu hoàn toàn:
   $$\sum_{i=1}^n (x_i - \mu) = \sum_{i=1}^n x_i - n\mu = n\mu - n\mu = \mathbf{0} \in \mathbb{R}^p$$
2. Đẳng thức trên chứng minh rằng tập hợp $n$ vector hàng $\{x_i - \mu\}_{i=1}^n$ là một hệ vector **phụ thuộc tuyến tính** (linearly dependent) trong $\mathbb{R}^p$, vì tồn tại tổ hợp tuyến tính với các hệ số đồng nhất bằng $1 \neq 0$ có tổng bằng vector $\mathbf{0}$:
   $$1 \cdot (x_1 - \mu) + 1 \cdot (x_2 - \mu) + \dots + 1 \cdot (x_n - \mu) = \mathbf{0}$$
3. Do đó, không gian span sinh bởi các hàng của $X_c$ có số chiều tối đa không vượt quá $n - 1$:
   $$\dim(\text{rowspace}(X_c)) \le n - 1$$
4. Mặt khác, theo định lý cơ bản của đại số tuyến tính, hạng của ma trận bất kỳ kích thước $n \times p$ luôn bị chặn bởi số cột $p$:
   $$\text{rank}(X_c) \le p$$
5. Kết hợp hai bất đẳng thức ta thu được điều phải chứng minh:
   $$\text{rank}(X_c) \le \min(n - 1, \; p) = 1.499 \quad \blacksquare$$

---

### 1.3.3. Ý nghĩa Bản chất đối với Thực nghiệm Machine Learning ở Chặng 3

Kết quả toán học $\text{rank}(X_c) \le 1.499 \ll 12.288$ đưa ra các chỉ dẫn kiến trúc quan trọng làm mốc đối chuẩn cho các chặng tiếp theo:

1. **Bản chất hình học không gian (High-Dimensional Low-Sample-Size - HDLSS):**  
   Dù vector ảnh được biểu diễn hình thức trong không gian $12.288$ chiều, toàn bộ $1.500$ mẫu ảnh thực chất chỉ nằm gọn trên một siêu phẳng phẳng (affine hyperplane) có số chiều tối đa là $1.499$. Có ít nhất:
   $$p - (n - 1) = 12.288 - 1.499 = 10.789 \text{ chiều không gian hoàn toàn trống rỗng (null space)}$$
2. **Sự suy biến của Ma trận Hiệp phương sai mẫu (Singular Covariance Matrix):**  
   Ma trận hiệp phương sai mẫu kích thước lớn $S = \frac{1}{n-1} X_c^T X_c \in \mathbb{R}^{12.288 \times 12.288}$ có tối đa $1.499$ trị riêng (eigenvalues) mang giá trị dương khác không; còn lại chính xác ít nhất $10.789$ trị riêng **bằng 0 tuyệt đối**. Điều này khẳng định ma trận $S$ bị suy biến nặng, đồng thời giải thích vì sao PCA không thể cho quá $1.499$ thành phần chính có phương sai khác không, và các mô hình đối chứng tuyến tính (như Logistic Regression) cần chính quy hóa $L_2$ để tránh nghiệm phân kỳ.
3. **Chiến lược tính toán tối ưu qua Ma trận Gram (Dual PCA Trick):**  
   Khi thực hiện giảm chiều dữ liệu bằng PCA ở Chặng 3, thay vì phải phân tích phổ ma trận $S$ cỡ $12.288 \times 12.288$ (tiêu hao hơn $1.2$ GB RAM cho định dạng float64), nhóm sẽ tính toán thông qua ma trận Gram:
   $$K = X_c X_c^T \in \mathbb{R}^{1.500 \times 1.500}$$
   Ma trận $K$ chỉ tiêu tốn khoảng $18$ MB RAM, cho phép thuật toán PCA tự code bằng thuần NumPy đạt tốc độ xử lý nhanh hơn hàng chục lần so với cách tính thông thường.

---

## 1.4. Bảng Kiểm kê Dữ liệu Thực tế và Đối chiếu Mốc Tham chiếu Đề tài

Quá trình quét và nạp dữ liệu được thực hiện tự động và nghiêm ngặt thông qua module [data/tien_xu_ly.py](file:///d:/DoAn/HocMay/BaoCaoCuoiKi/BaoCaoCuoiKi/data/tien_xu_ly.py) (và [data/nap.py](file:///d:/DoAn/HocMay/BaoCaoCuoiKi/BaoCaoCuoiKi/data/nap.py)):
* Kiểm tra toàn vẹn từng tệp ảnh bằng thư viện Pillow (`Image.verify()`), tự động loại bỏ các tệp tin hỏng hoặc tệp rác hệ thống (`.DS_Store`, `Thumbs.db`).
* Chuyển đổi toàn bộ ảnh sang hệ màu chuẩn RGB, resize về $64 \times 64$ bằng nội suy `LANCZOS`, chuẩn hóa dải pixel về $[0.0, 1.0]$ kiểu `float32`.
* Đóng gói toàn bộ ma trận đặc trưng $X$, vector nhãn $y$ và danh sách lớp vào bộ đệm nén [data/data_weather.npz](file:///d:/DoAn/HocMay/BaoCaoCuoiKi/BaoCaoCuoiKi/data/data_weather.npz).

Dưới đây là bảng số liệu kiểm kê thực tế được trích xuất trực tiếp từ bộ đệm nhị phân:

### Bảng 1.1: Bảng kiểm kê thực tế 1.500 ảnh và đối chiếu với mốc tham chiếu đề tài DA-08

| STT | Tên lớp ảnh (Class Name) | Thư mục dữ liệu nguồn | Số ảnh hợp lệ thực tế ($n_i$) | Số file hỏng / Bị loại bỏ | Mốc tham chiếu đề tài (~1.530) | Chênh lệch so với mốc | Tỷ lệ đạt (%) | Tình trạng ô khuyết (Missing) |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | **cloudy** (Nhiều mây) | `data/raw/cloudy/` | **300** | 0 | 300 | 0 | 100.0% | 0 (Đầy đủ) |
| 2 | **foggy** (Sương mù) | `data/raw/foggy/` | **300** | 0 | 300 | 0 | 100.0% | 0 (Đầy đủ) |
| 3 | **rainy** (Mưa) | `data/raw/rainy/` | **300** | 0 | 330 | -30 | 90.9% | 0 (Đầy đủ) |
| 4 | **shine** (Nắng quang) | `data/raw/shine/` | **250** | 0 | 250 | 0 | 100.0% | 0 (Đầy đủ) |
| 5 | **sunrise** (Bình minh) | `data/raw/sunrise/` | **350** | 0 | 350 | 0 | 100.0% | 0 (Đầy đủ) |
| **TỔNG** | **5 Lớp Thời Tiết** | `data/raw/` | **1.500** | **0** | **1.530** | **-30** | **98.0%** | **0 (Tuyệt đối)** |

### Ghi nhận Trung thực Khoa học về Dữ liệu Đầu vào:
1. **Tổng lượng mẫu hợp lệ:** Toàn bộ **1.500 bức ảnh** đều vượt qua kiểm tra `Image.verify()`, không có bất kỳ tệp tin nào bị hỏng (corrupted), tỷ lệ nạp đạt **98.0%** so với mốc lý thuyết $\approx 1.530$ ảnh.
2. **Độ lệch mẫu:** Lệch chính xác $-30$ ảnh ở lớp `rainy` (thực tế thu được $300$ ảnh so với mốc lý thuyết $330$ ảnh). Bốn lớp còn lại (`cloudy`, `foggy`, `shine`, `sunrise`) đều trùng khớp chính xác 100% với số lượng của bộ chuẩn. Sự chênh lệch $-30$ ảnh này được nhóm ghi nhận minh bạch và không ảnh hưởng đến tính đại diện thống kê của tập dữ liệu.
3. **Phân bố nhãn và Cân bằng lớp:** Lớp nhỏ nhất là `shine` ($250$ ảnh), lớp lớn nhất là `sunrise` ($350$ ảnh), tỷ số chênh lệch tối đa giữa các lớp là $\frac{350}{250} = 1.4 \le 1.5$. Đây là mức mất cân bằng nhẹ (mild imbalance), hoàn toàn phù hợp để áp dụng độ đo **Macro-F1** và kỹ thuật đánh giá chéo phân tầng (Stratified K-Fold Cross Validation).
4. **Trần số chiều kiểm chứng:** Với $n = 1.500$ ảnh thực tế, khẳng định trần số chiều toán học của tập dữ liệu là:
   $$\mathbf{\text{rank}(X_c) \le 1.499}$$
   Con số $1.499$ này được chốt làm chuẩn đối chiếu (benchmark ceiling) để kiểm chứng tính đúng đắn khi thực hiện phân rã trị riêng SVD/PCA ở Chặng 3.
