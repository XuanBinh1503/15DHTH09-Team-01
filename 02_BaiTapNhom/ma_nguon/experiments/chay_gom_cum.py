"""
experiments/chay_gom_cum.py
Thí nghiệm Nhánh GOM CỤM và Câu hỏi nghiên cứu N07 trên Waveform-5000.

Câu hỏi nghiên cứu N07: "Bộ dữ liệu sinh ra từ 3 sóng cơ sở, gom cụm KHÔNG NHÃN có tìm lại được đúng
3 nhóm không?"

Quy trình (không dùng nhãn trong lúc gom cụm; nhãn chỉ dùng để chấm điểm ARI và lập bảng chéo):
    1. Nạp dữ liệu (data/nap.py) -> kẹp ngoại lai +-3 sigma -> chuẩn hóa StandardScaler tự viết (data/tien_xu_ly.py).
    2. Quét k = 2..10 cho K-Means và Gom cụm phân cấp Ward; tính Silhouette, Davies-Bouldin, SSE.
    3. Với k = 3: ARI, độ chính xác khớp tối ưu, bảng chéo Cụm x Nhãn, ba cấu hình dữ liệu đối chiếu.

Quy tắc 4: hạt giống lấy từ np.random.default_rng(42); K-Means lặp SO_LAN_LAP lần độc lập, báo cáo mean +- std.

Chạy:  python experiments/chay_gom_cum.py      (từ thư mục gốc của dự án)
Đầu ra: results/gom_cum_quet_k.csv, results/gom_cum_ari.csv, results/bang_cheo_*.csv,
        results/thong_ke_gom_cum.txt, results/hinh/hinh8_gom_cum_quet_k.png, results/hinh/hinh9_bang_cheo_cum_nhan.png
"""

import os
import sys
import time

GOC = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, GOC)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data.nap import nap_du_lieu_waveform
from data.tien_xu_ly import ChuanHoaStandardScaler, xu_ly_outliers_capping
from models.gom_cum import (GomCumPhanCap, KMeansTuCaiDat, adjusted_rand_index, bang_cheo, davies_bouldin_score,
                            khop_cum_voi_nhan, ma_tran_khoang_cach, quet_so_cum_kmeans, quet_so_cum_phan_cap,
                            silhouette_score)

SEED = 42
SO_LAN_LAP = 10          # số lần chạy K-Means độc lập (Quy tắc 4: >= 5)
N_INIT = 5               # số lần khởi tạo trong mỗi lần chạy K-Means
CAC_K = list(range(2, 11))
THU_MUC_KQ = os.path.join(GOC, "results")
THU_MUC_HINH = os.path.join(THU_MUC_KQ, "hinh")
SO_DAC_TRUNG_SONG = 21   # x1..x21 mang tín hiệu sóng; x22..x40 là 19 chiều nhiễu thuần túy (Breiman et al., 1984)


def chuan_bi_du_lieu():
    """Nạp, kẹp ngoại lai, chuẩn hóa. Không dùng nhãn y ở bước này."""
    X, y, _ = nap_du_lieu_waveform(data_home=os.path.join(GOC, "data", "cache"))
    nhan = np.asarray(y).astype(int)
    X_sach = xu_ly_outliers_capping(X)
    X_chuan = ChuanHoaStandardScaler().fit_transform(np.asarray(X_sach))
    return np.asarray(X_chuan, dtype=np.float64), nhan


def pca_svd(X, n_tp):
    """Giảm chiều PCA bằng SVD thuần NumPy (chỉ để làm cấu hình đối chiếu): trả về điểm chiếu (n, n_tp)."""
    Xc = X - X.mean(axis=0)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    return Xc @ Vt[:n_tp].T


def trung_binh_va_do_lech(chuoi_dict, khoa):
    m = np.array([d[khoa] for d in chuoi_dict], dtype=np.float64)
    return m.mean(axis=0), m.std(axis=0, ddof=0)


def quet_k(X, seeds):
    """Quét k cho K-Means (mean +- std theo seed) và Ward (xác định, std = 0)."""
    D = ma_tran_khoang_cach(X)
    t0 = time.perf_counter()
    cac_lan = [quet_so_cum_kmeans(X, CAC_K, n_init=N_INIT, seed=int(s), D=D) for s in seeds]
    t_kmeans = time.perf_counter() - t0
    t0 = time.perf_counter()
    ward = quet_so_cum_phan_cap(X, CAC_K, "ward", D=D)
    t_ward = time.perf_counter() - t0

    hang = []
    for khoa in ("silhouette", "davies_bouldin", "sse"):
        mean, std = trung_binh_va_do_lech(cac_lan, khoa)
        for i, k in enumerate(CAC_K):
            hang.append({"thuat_toan": "K-Means", "k": k, "chi_so": khoa, "trung_binh": mean[i], "do_lech_chuan": std[i]})
            hang.append({"thuat_toan": "Phân cấp Ward", "k": k, "chi_so": khoa, "trung_binh": ward[khoa][i], "do_lech_chuan": 0.0})
    df = pd.DataFrame(hang)
    df.to_csv(os.path.join(THU_MUC_KQ, "gom_cum_quet_k.csv"), index=False, encoding="utf-8-sig")
    return cac_lan, ward, df, (t_kmeans, t_ward)


def ve_quet_k(cac_lan, ward):
    """Hình 8: Silhouette, Davies-Bouldin và SSE theo k cho hai thuật toán."""
    fig, truc = plt.subplots(1, 3, figsize=(15, 4.2))
    tieu_de = {"silhouette": ("Hệ số bóng (Silhouette) - càng cao càng tốt", "Silhouette"),
               "davies_bouldin": ("Chỉ số Davies-Bouldin - càng thấp càng tốt", "Davies-Bouldin"),
               "sse": ("SSE (quán tính) - tìm điểm khuỷu", "SSE")}
    for ax, khoa in zip(truc, ("silhouette", "davies_bouldin", "sse")):
        mean, std = trung_binh_va_do_lech(cac_lan, khoa)
        ax.plot(CAC_K, mean, "o-", color="tab:blue", label=f"K-Means (trung bình {SO_LAN_LAP} lần)")
        ax.fill_between(CAC_K, mean - std, mean + std, color="tab:blue", alpha=0.2)
        ax.plot(CAC_K, ward[khoa], "s--", color="tab:red", label="Phân cấp Ward")
        ax.axvline(3, color="gray", ls=":", lw=1)
        ax.set_title(tieu_de[khoa][0], fontsize=10)
        ax.set_xlabel("Số cụm k")
        ax.set_ylabel(tieu_de[khoa][1])
        ax.set_xticks(CAC_K)
        ax.grid(alpha=0.3)
    truc[0].legend(fontsize=8)
    fig.suptitle("Quét số cụm k = 2..10 trên Waveform-5000 (40 chiều đã chuẩn hóa); đường chấm: k = 3 (số lớp thật)", fontsize=11)
    fig.tight_layout()
    os.makedirs(THU_MUC_HINH, exist_ok=True)
    fig.savefig(os.path.join(THU_MUC_HINH, "hinh8_gom_cum_quet_k.png"), dpi=150)
    plt.close(fig)


def danh_gia_k3(ten, X, nhan_that, seeds):
    """
    Đánh giá ngoại tại tại k = 3 cho một cấu hình dữ liệu.
    Trả về: (danh sách dòng kết quả, dict các bảng chéo {thuật toán: (bảng, tên)}).
    """
    D = ma_tran_khoang_cach(X)
    ket_qua_km = []
    for s in seeds:
        mo = KMeansTuCaiDat(n_cum=3, n_init=N_INIT, seed=int(s)).fit(X)
        bang, _, _ = bang_cheo(nhan_that, mo.nhan_)
        ket_qua_km.append({"ari": adjusted_rand_index(nhan_that, mo.nhan_), "khop": khop_cum_voi_nhan(bang)[2],
                           "sil": silhouette_score(X, mo.nhan_, D=D), "sse": mo.quan_tinh_, "nhan": mo.nhan_})
    tot_nhat = min(ket_qua_km, key=lambda d: d["sse"])      # lần chạy có SSE nhỏ nhất: lựa chọn không dùng nhãn
    dong = [{"cau_hinh": ten, "thuat_toan": f"K-Means (trung bình {SO_LAN_LAP} lần)",
             "ARI_trung_binh": np.mean([d["ari"] for d in ket_qua_km]), "ARI_do_lech": np.std([d["ari"] for d in ket_qua_km]),
             "khop_toi_uu_trung_binh": np.mean([d["khop"] for d in ket_qua_km]), "khop_toi_uu_do_lech": np.std([d["khop"] for d in ket_qua_km]),
             "silhouette_k3": np.mean([d["sil"] for d in ket_qua_km])}]
    bang_chéo = {"K-Means": bang_cheo(nhan_that, tot_nhat["nhan"])[0]}
    cay = GomCumPhanCap(lien_ket="ward").fit(X)
    for lk in ("ward", "average", "complete", "single"):
        nhan = cay.cat(3) if lk == "ward" else GomCumPhanCap(3, lk).fit(X).nhan_
        bang = bang_cheo(nhan_that, nhan)[0]
        dong.append({"cau_hinh": ten, "thuat_toan": f"Phân cấp {lk} (xác định)", "ARI_trung_binh": adjusted_rand_index(nhan_that, nhan),
                     "ARI_do_lech": 0.0, "khop_toi_uu_trung_binh": khop_cum_voi_nhan(bang)[2], "khop_toi_uu_do_lech": 0.0,
                     "silhouette_k3": silhouette_score(X, nhan, D=D)})
        if lk == "ward":
            bang_chéo["Ward"] = bang
    return dong, bang_chéo


def ve_bang_cheo(cac_bang):
    """Hình 9: bản đồ nhiệt bảng chéo Cụm x Nhãn cho cấu hình chính (40 chiều) và đối chiếu (21 chiều sóng)."""
    fig, truc = plt.subplots(2, 2, figsize=(9, 7.5))
    for i, (ten_ch, bang_ch) in enumerate(cac_bang.items()):
        for j, (ten_tt, bang) in enumerate(bang_ch.items()):
            ax = truc[i, j]
            ax.imshow(bang, cmap="Blues")
            for a in range(bang.shape[0]):
                for b in range(bang.shape[1]):
                    ax.text(b, a, bang[a, b], ha="center", va="center", color="white" if bang[a, b] > bang.max() / 2 else "black")
            ax.set_xticks(range(3), [f"Lớp {c}" for c in range(3)])
            ax.set_yticks(range(3), [f"Cụm {c}" for c in range(3)])
            ax.set_title(f"{ten_ch}\n{ten_tt}", fontsize=9)
    fig.suptitle("Bảng chéo Cụm x Nhãn thật tại k = 3 (hàng: cụm tìm được, cột: lớp sóng thật)", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(THU_MUC_HINH, "hinh9_bang_cheo_cum_nhan.png"), dpi=150)
    plt.close(fig)


def mo_phong_song_chiem_uu(n=5000, seed=SEED):
    """
    Mô phỏng lại bộ sinh Waveform theo công thức trong mô tả của Breiman et al. (1984) (xem data/nap.py):
        h1(t) = max(6 - |t - 11|, 0), h2(t) = h1(t - 4), h3(t) = h1(t + 4), t = 1..21
        Lớp 0: u*h1 + (1-u)*h2 + e;  Lớp 1: u*h1 + (1-u)*h3 + e;  Lớp 2: u*h2 + (1-u)*h3 + e
        u ~ U(0,1), e ~ N(0,1); thêm 19 chiều nhiễu N(0,1).
    Ngoài nhãn lớp, trả về nhãn "sóng chiếm ưu thế" (sóng có trọng số > 0,5 trong tổ hợp) mà dữ liệu thật KHÔNG có.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(1, 22)
    h = np.stack([np.maximum(6 - np.abs(t - 11), 0), np.maximum(6 - np.abs(t - 4 - 11), 0), np.maximum(6 - np.abs(t + 4 - 11), 0)])
    cap_song = np.array([(0, 1), (0, 2), (1, 2)])
    lop = rng.integers(0, 3, n)
    u = rng.uniform(size=n)
    song = u[:, None] * h[cap_song[lop, 0]] + (1 - u)[:, None] * h[cap_song[lop, 1]]
    chiem_uu = np.where(u > 0.5, cap_song[lop, 0], cap_song[lop, 1])
    X = np.hstack([song + rng.normal(size=(n, 21)), rng.normal(size=(n, 19))])
    return (X - X.mean(axis=0)) / X.std(axis=0), lop, chiem_uu


def bo_sung(X, nhan_that):
    """Các phân tích bổ sung phục vụ giải thích kết quả N07. Trả về danh sách dòng văn bản và lưu CSV."""
    dong = ["", "=== PHÂN TÍCH BỔ SUNG ==="]
    # (1) Bỏ 19 chiều nhiễu có làm đổi phân hoạch của K-Means không?
    a = KMeansTuCaiDat(3, n_init=N_INIT, seed=SEED).fit_predict(X)
    b = KMeansTuCaiDat(3, n_init=N_INIT, seed=SEED).fit_predict(X[:, :SO_DAC_TRUNG_SONG])
    dong.append(f"ARI giữa phân hoạch K-Means k=3 trên 40 chiều và trên 21 chiều sóng = {adjusted_rand_index(a, b):.4f}")
    # (2) Cấu trúc ở k = 2 (k mà Silhouette và Davies-Bouldin ưu tiên)
    nhan2 = KMeansTuCaiDat(2, n_init=N_INIT, seed=SEED).fit_predict(X)
    bang2 = bang_cheo(nhan_that, nhan2)[0]
    pd.DataFrame(bang2, index=["Cụm 0", "Cụm 1"], columns=[f"Lớp {j}" for j in range(3)]).to_csv(
        os.path.join(THU_MUC_KQ, "bang_cheo_A_40chieu_kmeans_k2.csv"), encoding="utf-8-sig")
    dong.append(f"K-Means k=2: ARI = {adjusted_rand_index(nhan_that, nhan2):.4f}; bảng chéo (hàng: cụm, cột: lớp)\n{bang2}")
    # (3) Kiểm chứng giả thuyết 'K-Means tìm sóng chiếm ưu thế' bằng dữ liệu mô phỏng
    hang = []
    for ten, cot in (("mô phỏng 40 chiều", slice(None)), ("mô phỏng 21 chiều sóng", slice(0, SO_DAC_TRUNG_SONG))):
        Xs, lop, chiem_uu = mo_phong_song_chiem_uu()
        cum = KMeansTuCaiDat(3, n_init=N_INIT, seed=SEED).fit_predict(Xs[:, cot])
        hang.append({"du_lieu": ten, "ARI_voi_lop": adjusted_rand_index(lop, cum), "ARI_voi_song_chiem_uu": adjusted_rand_index(chiem_uu, cum)})
        if ten == "mô phỏng 40 chiều":
            bang_song = bang_cheo(chiem_uu, cum)[0]
    pd.DataFrame(hang).to_csv(os.path.join(THU_MUC_KQ, "gom_cum_kiem_chung_mo_phong.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(bang_song, index=[f"Cụm {i}" for i in range(3)], columns=["h1 chiếm ưu thế", "h2 chiếm ưu thế", "h3 chiếm ưu thế"]).to_csv(
        os.path.join(THU_MUC_KQ, "bang_cheo_mo_phong_cum_song_chiem_uu.csv"), encoding="utf-8-sig")
    dong.append("Kiểm chứng bằng mô phỏng bộ sinh Waveform (n = 5000):\n" + pd.DataFrame(hang).round(4).to_string(index=False))
    dong.append("Bảng chéo mô phỏng 40 chiều (hàng: cụm K-Means, cột: sóng chiếm ưu thế)\n" + str(bang_song))
    return dong


def chay_gom_cum():
    os.makedirs(THU_MUC_HINH, exist_ok=True)
    rng = np.random.default_rng(SEED)
    seeds = rng.integers(0, 2 ** 31 - 1, size=SO_LAN_LAP)
    X, nhan_that = chuan_bi_du_lieu()
    print(f"[*] Dữ liệu: {X.shape[0]} mẫu x {X.shape[1]} chiều; phân bố lớp: {np.bincount(nhan_that).tolist()}")

    # ---- Bước 1: quét k ----
    print("[*] Quét k = 2..10 (K-Means và Phân cấp Ward)...")
    cac_lan, ward, df_quet, (t_km, t_ward) = quet_k(X, seeds)
    ve_quet_k(cac_lan, ward)
    print(f"    Thời gian: K-Means {SO_LAN_LAP} lần quét = {t_km:.1f} s; Ward (xây cây + quét) = {t_ward:.1f} s")

    # ---- Bước 2: câu hỏi N07 tại k = 3 ----
    print("[*] Đánh giá ARI và bảng chéo tại k = 3...")
    cau_hinh = {
        "A. 40 chiều đã chuẩn hóa (cấu hình chính)": X,
        "B. 21 chiều sóng x1..x21 (đối chiếu chẩn đoán)": X[:, :SO_DAC_TRUNG_SONG],
        "C. PCA 3 thành phần (SVD) từ 40 chiều": pca_svd(X, 3),
    }
    dong_ari, cac_bang = [], {}
    for ten, Xc in cau_hinh.items():
        dong, bang = danh_gia_k3(ten, Xc, nhan_that, seeds)
        dong_ari += dong
        cac_bang[ten] = bang
    df_ari = pd.DataFrame(dong_ari)
    df_ari.to_csv(os.path.join(THU_MUC_KQ, "gom_cum_ari.csv"), index=False, encoding="utf-8-sig")

    ten_ngan = {"A. 40 chiều đã chuẩn hóa (cấu hình chính)": "A_40chieu", "B. 21 chiều sóng x1..x21 (đối chiếu chẩn đoán)": "B_21chieu"}
    for ten, bang_ch in cac_bang.items():
        if ten in ten_ngan:
            for tt, bang in bang_ch.items():
                pd.DataFrame(bang, index=[f"Cụm {i}" for i in range(3)], columns=[f"Lớp {j}" for j in range(3)]).to_csv(
                    os.path.join(THU_MUC_KQ, f"bang_cheo_{ten_ngan[ten]}_{tt.lower().replace('-', '')}.csv"), encoding="utf-8-sig")
    ve_bang_cheo({ten: cac_bang[ten] for ten in ten_ngan})

    # ---- Tóm tắt ra màn hình và tệp văn bản ----
    pd.set_option("display.width", 200)
    with open(os.path.join(THU_MUC_KQ, "thong_ke_gom_cum.txt"), "w", encoding="utf-8") as f:
        def ghi(s=""):
            print(s)
            f.write(s + "\n")
        ghi("=== QUÉT k (trung bình của K-Means qua %d lần; Ward xác định) ===" % SO_LAN_LAP)
        for khoa in ("silhouette", "davies_bouldin"):
            bang = df_quet[df_quet.chi_so == khoa].pivot(index="k", columns="thuat_toan", values="trung_binh")
            ghi(f"\n[{khoa}]\n{bang.round(4).to_string()}")
        for tt in ("K-Means", "Phân cấp Ward"):
            sub = df_quet[(df_quet.thuat_toan == tt)]
            ghi(f"\nk tốt nhất của {tt}: Silhouette cao nhất tại k = {int(sub[sub.chi_so == 'silhouette'].sort_values('trung_binh').iloc[-1].k)}; "
                f"Davies-Bouldin thấp nhất tại k = {int(sub[sub.chi_so == 'davies_bouldin'].sort_values('trung_binh').iloc[0].k)}")
        ghi("\n=== ARI TẠI k = 3 ===")
        ghi(df_ari.round(4).to_string(index=False))
        ghi("\n=== BẢNG CHÉO (hàng = cụm, cột = lớp thật) ===")
        for ten in ten_ngan:
            for tt, bang in cac_bang[ten].items():
                ghi(f"\n{ten} - {tt}\n{pd.DataFrame(bang, index=['Cụm 0', 'Cụm 1', 'Cụm 2'], columns=['Lớp 0', 'Lớp 1', 'Lớp 2']).to_string()}")
        for d in bo_sung(X, nhan_that):
            ghi(d)
    print("[OK] Hoàn tất. Kết quả trong thư mục results/.")


if __name__ == "__main__":
    chay_gom_cum()
