"""
Module: models/gom_cum.py
Mục đích: Nhánh GOM CỤM của Đề tài N07 (Waveform-5000), gồm
    - 2 thuật toán gom cụm KHÁC NGUYÊN LÝ:
        (1) K-Means (Lloyd) - dựa trên TÂM cụm, khởi tạo k-means++;
        (2) Gom cụm phân cấp tích tụ (Agglomerative Hierarchical Clustering) - dựa trên LIÊN KẾT,
            hỗ trợ 4 kiểu liên kết: ward, average, complete, single;
    - 2 chỉ số đánh giá NỘI TẠI (không cần nhãn): Silhouette và Davies-Bouldin;
    - Chỉ số đánh giá NGOẠI TẠI (đối chiếu nhãn thật): Adjusted Rand Index (ARI) và bảng chéo Cụm x Nhãn.

Quy tắc dự án (xem biên bản họp 1):
    - Quy tắc 1: thuật toán lõi tự viết 100% bằng NumPy thuần. File này CHỈ import numpy.
    - Quy tắc 2: scikit-learn chỉ dùng trong tests/ để đối chiếu (xem tests/test_gom_cum.py).
    - Quy tắc 4: hạt giống ngẫu nhiên lấy từ np.random.default_rng(seed), mặc định seed = 42.
    - Quy tắc 5: chú thích tiếng Việt tại các khối toán học.

Thư viện phụ thuộc của module này: numpy >= 1.23 (xem models/gom_cum_phu_thuoc.txt).

Quy ước chung:
    X     : mảng numpy kích thước (n, d), n mẫu, d đặc trưng (nên đã kẹp ngoại lai và chuẩn hóa).
    nhan  : mảng nguyên kích thước (n,), nhãn cụm hoặc nhãn lớp (giá trị bất kỳ, hàm sẽ mã hóa lại).
"""

import itertools

import numpy as np


# ==============================================================================
# PHẦN 1: KHOẢNG CÁCH
# ==============================================================================

def khoang_cach_binh_phuong(A, B):
    """
    Ma trận bình phương khoảng cách Euclid giữa mọi cặp (hàng của A, hàng của B).

    Công thức khai triển (tránh vòng lặp, chạy bằng nhân ma trận):
        ||a - b||^2 = ||a||^2 + ||b||^2 - 2 <a, b>
    Do sai số làm tròn, kết quả có thể xuất hiện giá trị âm cực nhỏ (~ -1e-13) nên được kẹp về >= 0.

    Tham số:
        A (ndarray): (n, d).   B (ndarray): (m, d).
    Trả về:
        ndarray (n, m) các giá trị >= 0.
    """
    aa = np.einsum("ij,ij->i", A, A)[:, None]
    bb = np.einsum("ij,ij->i", B, B)[None, :]
    d2 = aa + bb - 2.0 * (A @ B.T)
    np.maximum(d2, 0.0, out=d2)
    return d2


def ma_tran_khoang_cach(X):
    """Ma trận khoảng cách Euclid đối xứng (n, n), đường chéo bằng 0."""
    d2 = khoang_cach_binh_phuong(X, X)
    np.fill_diagonal(d2, 0.0)
    return np.sqrt(d2)


def _ma_hoa_nhan(nhan):
    """Mã hóa nhãn bất kỳ về 0..K-1. Trả về (nhan_ma_hoa, các_giá_trị_gốc)."""
    gia_tri, ma = np.unique(np.asarray(nhan), return_inverse=True)
    return ma.astype(np.int64), gia_tri


# ==============================================================================
# PHẦN 2: THUẬT TOÁN 1 - K-MEANS (LLOYD) DỰA TRÊN TÂM CỤM
# ==============================================================================

class KMeansTuCaiDat:
    """
    K-Means theo thuật toán Lloyd (1982), khởi tạo k-means++ (Arthur & Vassilvitskii, 2007).

    Hàm mục tiêu (tổng bình phương sai số trong cụm - SSE / quán tính):
        J = sum_{c=1}^{k} sum_{x_i in C_c} ||x_i - mu_c||^2
    Mỗi vòng lặp Lloyd gồm 2 bước, cả hai đều làm J không tăng:
        (a) Gán: x_i -> cụm có tâm gần nhất;
        (b) Cập nhật: mu_c = trung bình các điểm thuộc cụm c.

    Tham số:
        n_cum (int): số cụm k.
        n_init (int): số lần khởi tạo ngẫu nhiên độc lập, giữ lần có J nhỏ nhất.
        max_iter (int): số vòng lặp Lloyd tối đa cho mỗi lần khởi tạo.
        tol (float): ngưỡng hội tụ tương đối. Dừng khi tổng bình phương dịch chuyển tâm
                     <= tol * trung bình phương sai các đặc trưng.
        khoi_tao (str): "kmeans++" (mặc định) hoặc "ngau_nhien".
        seed (int): hạt giống cho np.random.default_rng.

    Thuộc tính sau khi fit:
        tam_cum_ (k, d), nhan_ (n,), quan_tinh_ (float, SSE tốt nhất), so_vong_lap_ (int).
    """

    def __init__(self, n_cum=3, n_init=10, max_iter=300, tol=1e-4, khoi_tao="kmeans++", seed=42):
        if n_cum < 1:
            raise ValueError("n_cum phải >= 1")
        self.n_cum = n_cum
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        self.khoi_tao = khoi_tao
        self.seed = seed
        self.tam_cum_ = None
        self.nhan_ = None
        self.quan_tinh_ = None
        self.so_vong_lap_ = None

    # ---- khởi tạo tâm ----
    def _khoi_tao_tam(self, X, rng):
        n = X.shape[0]
        k = self.n_cum
        if self.khoi_tao == "ngau_nhien":
            return X[rng.choice(n, size=k, replace=False)].copy()
        # k-means++: tâm thứ nhất chọn đều ngẫu nhiên; mỗi tâm sau chọn với xác suất
        # tỷ lệ với D(x)^2 = bình phương khoảng cách tới tâm đã chọn gần nhất.
        tam = np.empty((k, X.shape[1]))
        tam[0] = X[rng.integers(n)]
        d2 = khoang_cach_binh_phuong(X, tam[:1])[:, 0]
        for j in range(1, k):
            tong = d2.sum()
            if tong <= 0:  # mọi điểm trùng tâm đã chọn: chọn ngẫu nhiên
                chon = rng.integers(n)
            else:
                chon = rng.choice(n, p=d2 / tong)
            tam[j] = X[chon]
            d2 = np.minimum(d2, khoang_cach_binh_phuong(X, tam[j:j + 1])[:, 0])
        return tam

    # ---- một lần chạy Lloyd ----
    def _lloyd(self, X, tam, nguong):
        k = self.n_cum
        nhan = None
        for vong in range(1, self.max_iter + 1):
            d2 = khoang_cach_binh_phuong(X, tam)
            nhan = np.argmin(d2, axis=1)                       # (a) bước gán
            tam_moi = np.empty_like(tam)
            for c in range(k):                                  # (b) bước cập nhật
                thanh_vien = X[nhan == c]
                if len(thanh_vien) == 0:
                    # Cụm rỗng: đặt tâm vào điểm đang xa tâm gần nhất của nó nhất
                    xa_nhat = np.argmax(d2[np.arange(len(X)), nhan])
                    tam_moi[c] = X[xa_nhat]
                else:
                    tam_moi[c] = thanh_vien.mean(axis=0)
            dich_chuyen = ((tam_moi - tam) ** 2).sum()
            tam = tam_moi
            if dich_chuyen <= nguong:
                break
        # gán lần cuối theo tâm cuối để nhãn và quán tính nhất quán
        d2 = khoang_cach_binh_phuong(X, tam)
        nhan = np.argmin(d2, axis=1)
        quan_tinh = d2[np.arange(len(X)), nhan].sum()
        return tam, nhan, quan_tinh, vong

    def fit(self, X):
        X = np.asarray(X, dtype=np.float64)
        rng = np.random.default_rng(self.seed)
        nguong = self.tol * np.mean(np.var(X, axis=0))
        tot_nhat = None
        for _ in range(self.n_init):
            tam0 = self._khoi_tao_tam(X, rng)
            ket_qua = self._lloyd(X, tam0, nguong)
            if tot_nhat is None or ket_qua[2] < tot_nhat[2]:
                tot_nhat = ket_qua
        self.tam_cum_, self.nhan_, self.quan_tinh_, self.so_vong_lap_ = tot_nhat
        return self

    def predict(self, X):
        """Gán điểm mới vào cụm có tâm gần nhất."""
        return np.argmin(khoang_cach_binh_phuong(np.asarray(X, dtype=np.float64), self.tam_cum_), axis=1)

    def fit_predict(self, X):
        return self.fit(X).nhan_


# ==============================================================================
# PHẦN 3: THUẬT TOÁN 2 - GOM CỤM PHÂN CẤP TÍCH TỤ DỰA TRÊN LIÊN KẾT
# ==============================================================================

KIEU_LIEN_KET = ("ward", "average", "complete", "single")


def _cap_nhat_lance_williams(kieu, d_ak, d_bk, d_ab, sa, sb, sk):
    """
    Công thức Lance-Williams: khoảng cách từ cụm mới (A hợp B) tới mỗi cụm K còn lại.

        ward     : ((sa+sk) d_ak + (sb+sk) d_bk - sk d_ab) / (sa+sb+sk)   (trên bình phương khoảng cách)
        average  : (sa d_ak + sb d_bk) / (sa + sb)                        (UPGMA, trên khoảng cách)
        complete : max(d_ak, d_bk)
        single   : min(d_ak, d_bk)
    trong đó sa, sb, sk là kích thước (số điểm) của các cụm.
    """
    if kieu == "ward":
        return ((sa + sk) * d_ak + (sb + sk) * d_bk - sk * d_ab) / (sa + sb + sk)
    if kieu == "average":
        return (sa * d_ak + sb * d_bk) / (sa + sb)
    if kieu == "complete":
        return np.maximum(d_ak, d_bk)
    return np.minimum(d_ak, d_bk)  # single


def xay_cay_lien_ket(X, kieu="ward"):
    """
    Xây toàn bộ cây phân cấp bằng thuật toán chuỗi láng giềng gần nhất (nearest-neighbour chain).

    Ý tưởng: duy trì một chuỗi cụm a_1 -> a_2 -> ... trong đó a_{i+1} là láng giềng gần nhất của a_i.
    Khi gặp cặp láng giềng gần nhất của nhau (mutual nearest neighbours) thì gộp. Với các kiểu liên kết
    "khả quy" (ward, average, complete, single) thao tác gộp này cho cùng cây phân cấp với thuật toán
    ngây thơ O(n^3), nhưng chỉ tốn O(n^2) thời gian và bộ nhớ (ma trận khoảng cách n x n).

    Tham số:
        X (ndarray): (n, d).   kieu (str): một trong KIEU_LIEN_KET.
    Trả về:
        Z (ndarray): (n-1, 4) theo quy ước của scipy: mỗi hàng = [id_cum_1, id_cum_2, độ_cao, kích_thước].
                     id < n là điểm gốc, id >= n là cụm tạo ở phép gộp thứ (id - n). Các hàng đã sắp
                     theo độ cao tăng dần. Với "ward", độ cao = sqrt(2 * tăng SSE) (khớp scipy).
        dai_dien (ndarray): (2n-1,) một điểm gốc đại diện cho mỗi nút (dùng khi cắt cây).
    """
    if kieu not in KIEU_LIEN_KET:
        raise ValueError(f"kieu phải thuộc {KIEU_LIEN_KET}")
    X = np.asarray(X, dtype=np.float64)
    n = X.shape[0]
    if kieu == "ward":
        D = khoang_cach_binh_phuong(X, X)       # Ward làm việc trên bình phương khoảng cách
    else:
        D = ma_tran_khoang_cach(X)
    np.fill_diagonal(D, np.inf)

    kich_thuoc = np.ones(n)
    hoat_dong = np.ones(n, dtype=bool)
    nut_tai_vi_tri = np.arange(n)               # id nút (kiểu scipy) đang chiếm mỗi vị trí hàng/cột của D
    dai_dien = np.concatenate([np.arange(n), np.zeros(n - 1, dtype=np.int64)])
    gop = []                                     # danh sách (id1, id2, độ_cao, kích_thước) theo thứ tự tạo
    chuoi = []

    for buoc in range(n - 1):
        if not chuoi:
            chuoi.append(int(np.argmax(hoat_dong)))      # cụm hoạt động đầu tiên
        while True:
            a = chuoi[-1]
            hang = D[a]
            c = int(np.argmin(hang))
            if len(chuoi) > 1 and hang[chuoi[-2]] <= hang[c]:
                c = chuoi[-2]                             # hòa: ưu tiên phần tử trước trong chuỗi
            if len(chuoi) > 1 and c == chuoi[-2]:
                break                                     # a và c là láng giềng gần nhất của nhau
            chuoi.append(c)
        a = chuoi.pop()
        b = chuoi.pop()
        d_ab = D[a, b]
        sa, sb = kich_thuoc[a], kich_thuoc[b]

        # cập nhật khoảng cách từ cụm mới (đặt ở vị trí b) tới các cụm còn lại, rồi loại cụm a
        khac = np.flatnonzero(hoat_dong)
        khac = khac[(khac != a) & (khac != b)]
        if len(khac):
            moi = _cap_nhat_lance_williams(kieu, D[a, khac], D[b, khac], d_ab, sa, sb, kich_thuoc[khac])
            D[b, khac] = moi
            D[khac, b] = moi
        D[a, :] = np.inf
        D[:, a] = np.inf
        hoat_dong[a] = False
        kich_thuoc[b] = sa + sb

        do_cao = np.sqrt(max(d_ab, 0.0)) if kieu == "ward" else d_ab
        id_moi = n + buoc
        gop.append((nut_tai_vi_tri[a], nut_tai_vi_tri[b], do_cao, sa + sb))
        dai_dien[id_moi] = dai_dien[nut_tai_vi_tri[a]]
        nut_tai_vi_tri[b] = id_moi

    Z = np.array(gop, dtype=np.float64)
    # Thuật toán chuỗi có thể tạo các phép gộp không theo thứ tự độ cao; sắp xếp ổn định theo độ cao.
    # Với các liên kết đơn điệu, phép gộp cha luôn có độ cao >= con nên thứ tự mới vẫn hợp lệ.
    thu_tu = np.argsort(Z[:, 2], kind="stable")
    return Z[thu_tu], dai_dien


def cat_cay(Z, dai_dien, n_cum):
    """
    Cắt cây phân cấp để được đúng n_cum cụm: áp dụng (n - n_cum) phép gộp có độ cao thấp nhất.

    Cài đặt bằng cấu trúc Union-Find trên các điểm gốc.
    Trả về: nhan (n,) giá trị 0..n_cum-1, đánh số theo thứ tự xuất hiện đầu tiên.
    """
    n = Z.shape[0] + 1
    if not 1 <= n_cum <= n:
        raise ValueError("n_cum phải trong [1, n]")
    cha = np.arange(n)

    def tim(i):
        while cha[i] != i:
            cha[i] = cha[cha[i]]      # nén đường đi
            i = cha[i]
        return i

    for hang in Z[: n - n_cum]:
        ra, rb = tim(dai_dien[int(hang[0])]), tim(dai_dien[int(hang[1])])
        if ra != rb:
            cha[rb] = ra
    goc = np.array([tim(i) for i in range(n)])
    _, nhan = np.unique(goc, return_inverse=True)
    # đánh số lại theo thứ tự xuất hiện đầu tiên cho ổn định khi in bảng
    thu_tu_xuat_hien = {}
    return np.array([thu_tu_xuat_hien.setdefault(v, len(thu_tu_xuat_hien)) for v in nhan], dtype=np.int64)


class GomCumPhanCap:
    """
    Gom cụm phân cấp tích tụ (bottom-up): bắt đầu mỗi điểm là một cụm, lặp gộp hai cụm gần nhất
    theo kiểu liên kết cho đến khi còn n_cum cụm.

    Tham số:
        n_cum (int): số cụm cần cắt.
        lien_ket (str): "ward" (cực tiểu hóa tăng SSE, ưa cụm tròn đều),
                        "average", "complete", "single".
    Thuộc tính sau khi fit: nhan_ (n,), cay_ (Z), dai_dien_.
    Dùng `cat(k)` để lấy nhãn ứng với số cụm k khác mà không phải xây lại cây (tiện cho quét k = 2..10).
    """

    def __init__(self, n_cum=3, lien_ket="ward"):
        self.n_cum = n_cum
        self.lien_ket = lien_ket
        self.cay_ = None
        self.dai_dien_ = None
        self.nhan_ = None

    def fit(self, X):
        self.cay_, self.dai_dien_ = xay_cay_lien_ket(X, self.lien_ket)
        self.nhan_ = self.cat(self.n_cum)
        return self

    def cat(self, k):
        return cat_cay(self.cay_, self.dai_dien_, k)

    def fit_predict(self, X):
        return self.fit(X).nhan_


# ==============================================================================
# PHẦN 4: CHỈ SỐ ĐÁNH GIÁ NỘI TẠI (KHÔNG CẦN NHÃN)
# ==============================================================================

def silhouette_score(X, nhan, D=None):
    """
    Hệ số bóng (Silhouette) trung bình - Rousseeuw (1987).

    Với điểm i thuộc cụm C(i):
        a(i) = trung bình khoảng cách từ i tới các điểm KHÁC trong C(i)      (độ kết dính)
        b(i) = min_{C != C(i)} trung bình khoảng cách từ i tới các điểm của C (độ tách biệt)
        s(i) = (b(i) - a(i)) / max(a(i), b(i)),   s(i) = 0 nếu cụm của i chỉ có 1 điểm.
    Chỉ số = trung bình s(i) trên mọi điểm; nằm trong [-1, 1], càng lớn càng tốt.

    Tham số: D (ndarray, tùy chọn) là ma trận khoảng cách Euclid đã tính sẵn (n, n) để tái sử dụng.
    """
    ma, _ = _ma_hoa_nhan(nhan)
    K = ma.max() + 1
    if not 2 <= K <= len(ma) - 1:
        raise ValueError("Silhouette cần 2 <= số cụm <= n - 1")
    if D is None:
        D = ma_tran_khoang_cach(np.asarray(X, dtype=np.float64))
    one_hot = np.eye(K)[ma]                              # (n, K)
    tong = D @ one_hot                                   # tong[i, c] = tổng khoảng cách từ i tới cụm c
    dem = one_hot.sum(axis=0)                            # kích thước từng cụm
    n = len(ma)
    idx = np.arange(n)
    own = dem[ma]
    a = np.zeros(n)
    co_nhieu_hon_1 = own > 1
    a[co_nhieu_hon_1] = tong[idx, ma][co_nhieu_hon_1] / (own[co_nhieu_hon_1] - 1)
    tb = tong / dem                                      # trung bình tới từng cụm
    tb[idx, ma] = np.inf                                 # loại cụm của chính i khi lấy min
    b = tb.min(axis=1)
    mau = np.maximum(a, b)
    s = np.zeros(n)
    hop_le = co_nhieu_hon_1 & (mau > 0)
    s[hop_le] = (b[hop_le] - a[hop_le]) / mau[hop_le]
    return float(s.mean())


def davies_bouldin_score(X, nhan):
    """
    Chỉ số Davies-Bouldin (1979) - càng NHỎ càng tốt (>= 0).

        S_i  = trung bình khoảng cách từ các điểm của cụm i tới tâm cụm i      (độ phân tán)
        M_ij = khoảng cách giữa tâm cụm i và tâm cụm j                           (độ tách biệt)
        R_ij = (S_i + S_j) / M_ij
        DB   = (1/K) * sum_i max_{j != i} R_ij
    """
    X = np.asarray(X, dtype=np.float64)
    ma, _ = _ma_hoa_nhan(nhan)
    K = ma.max() + 1
    if K < 2:
        raise ValueError("Davies-Bouldin cần ít nhất 2 cụm")
    tam = np.array([X[ma == c].mean(axis=0) for c in range(K)])
    S = np.array([np.sqrt(((X[ma == c] - tam[c]) ** 2).sum(axis=1)).mean() for c in range(K)])
    M = np.sqrt(khoang_cach_binh_phuong(tam, tam))
    np.fill_diagonal(M, np.inf)                          # loại j = i
    R = (S[:, None] + S[None, :]) / M
    return float(R.max(axis=1).mean())


def tong_binh_phuong_sai_so(X, nhan):
    """SSE (quán tính) của một phân hoạch: tổng bình phương khoảng cách tới tâm cụm của chính nó."""
    X = np.asarray(X, dtype=np.float64)
    ma, _ = _ma_hoa_nhan(nhan)
    return float(sum(((X[ma == c] - X[ma == c].mean(axis=0)) ** 2).sum() for c in range(ma.max() + 1)))


# ==============================================================================
# PHẦN 5: ĐÁNH GIÁ NGOẠI TẠI (ĐỐI CHIẾU NHÃN THẬT)
# ==============================================================================

def bang_cheo(nhan_that, nhan_cum):
    """
    Bảng chéo (contingency table) Cụm x Nhãn: phần tử [i, j] = số mẫu thuộc cụm i và có nhãn thật j.

    Trả về: (bang (K_cum, K_nhan) int, gia_tri_cum, gia_tri_nhan).
    """
    cum, gt_cum = _ma_hoa_nhan(nhan_cum)
    lop, gt_lop = _ma_hoa_nhan(nhan_that)
    bang = np.zeros((len(gt_cum), len(gt_lop)), dtype=np.int64)
    np.add.at(bang, (cum, lop), 1)
    return bang, gt_cum, gt_lop


def adjusted_rand_index(nhan_that, nhan_cum):
    """
    Chỉ số Rand hiệu chỉnh (ARI) - Hubert & Arabie (1985).

    Từ bảng chéo n_ij, tổng hàng a_i, tổng cột b_j, tổng n:
        C2(m)    = m (m - 1) / 2
        Index    = sum_ij C2(n_ij)
        Expected = [sum_i C2(a_i)] [sum_j C2(b_j)] / C2(n)
        Max      = ( sum_i C2(a_i) + sum_j C2(b_j) ) / 2
        ARI      = (Index - Expected) / (Max - Expected)
    ARI = 1: hai phân hoạch trùng nhau (bất biến với việc đổi tên cụm); ARI ~ 0: ngang gán ngẫu nhiên;
    ARI có thể âm nếu kém hơn ngẫu nhiên.
    """
    bang, _, _ = bang_cheo(nhan_that, nhan_cum)
    n = bang.sum()
    c2 = lambda m: m * (m - 1) / 2.0
    index = c2(bang.astype(np.float64)).sum()
    tong_hang = c2(bang.sum(axis=1).astype(np.float64)).sum()
    tong_cot = c2(bang.sum(axis=0).astype(np.float64)).sum()
    ky_vong = tong_hang * tong_cot / c2(float(n))
    toi_da = (tong_hang + tong_cot) / 2.0
    if toi_da == ky_vong:          # trường hợp suy biến (cả hai chỉ có 1 cụm hoặc mọi cụm đơn lẻ)
        return 1.0
    return float((index - ky_vong) / (toi_da - ky_vong))


def khop_cum_voi_nhan(bang):
    """
    Ghép đôi 1-1 tốt nhất giữa cụm và nhãn thật (cực đại số mẫu nằm ở ô được ghép), bằng vét cạn hoán vị.
    Dùng để tính "độ chính xác khớp tối ưu" và liệt kê các mẫu bị gán nhầm cụm.

    Trả về: (ghep: dict cum -> nhan, so_mau_khop, ty_le_khop). Chỉ dùng khi số cụm, số nhãn <= 8.
    """
    K_cum, K_nhan = bang.shape
    if max(K_cum, K_nhan) > 8:
        raise ValueError("Vét cạn hoán vị chỉ dùng cho <= 8 cụm/nhãn")
    m = min(K_cum, K_nhan)
    tot_nhat, ghep_tot = -1, None
    for cum_chon in itertools.permutations(range(K_cum), m):
        for nhan_chon in itertools.permutations(range(K_nhan), m):
            tong = sum(bang[c, l] for c, l in zip(cum_chon, nhan_chon))
            if tong > tot_nhat:
                tot_nhat, ghep_tot = tong, dict(zip(cum_chon, nhan_chon))
    return ghep_tot, int(tot_nhat), float(tot_nhat / bang.sum())


# ==============================================================================
# PHẦN 6: QUÉT SỐ LƯỢNG CỤM k = 2..10
# ==============================================================================

def quet_so_cum_kmeans(X, cac_k=range(2, 11), n_init=5, seed=42, D=None):
    """
    Quét k bằng K-Means, tính Silhouette, Davies-Bouldin và SSE cho từng k.
    Trả về dict: {"k": [...], "silhouette": [...], "davies_bouldin": [...], "sse": [...]}.
    Dùng chung ma trận khoảng cách D (n, n) cho mọi k để tiết kiệm thời gian.
    """
    X = np.asarray(X, dtype=np.float64)
    if D is None:
        D = ma_tran_khoang_cach(X)
    kq = {"k": [], "silhouette": [], "davies_bouldin": [], "sse": []}
    for k in cac_k:
        nhan = KMeansTuCaiDat(n_cum=k, n_init=n_init, seed=seed).fit_predict(X)
        kq["k"].append(k)
        kq["silhouette"].append(silhouette_score(X, nhan, D=D))
        kq["davies_bouldin"].append(davies_bouldin_score(X, nhan))
        kq["sse"].append(tong_binh_phuong_sai_so(X, nhan))
    return kq


def quet_so_cum_phan_cap(X, cac_k=range(2, 11), lien_ket="ward", D=None, mo_hinh=None):
    """
    Quét k bằng gom cụm phân cấp. Cây chỉ xây MỘT lần (hoặc truyền mo_hinh đã fit), sau đó cắt ở từng k.
    Trả về dict cùng khuôn với quet_so_cum_kmeans.
    """
    X = np.asarray(X, dtype=np.float64)
    if D is None:
        D = ma_tran_khoang_cach(X)
    if mo_hinh is None:
        mo_hinh = GomCumPhanCap(n_cum=2, lien_ket=lien_ket).fit(X)
    kq = {"k": [], "silhouette": [], "davies_bouldin": [], "sse": []}
    for k in cac_k:
        nhan = mo_hinh.cat(k)
        kq["k"].append(k)
        kq["silhouette"].append(silhouette_score(X, nhan, D=D))
        kq["davies_bouldin"].append(davies_bouldin_score(X, nhan))
        kq["sse"].append(tong_binh_phuong_sai_so(X, nhan))
    return kq
