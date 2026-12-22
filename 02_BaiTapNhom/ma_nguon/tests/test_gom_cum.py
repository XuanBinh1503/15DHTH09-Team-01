"""
Kiểm thử đơn vị cho models/gom_cum.py: đối chiếu bản tự cài đặt (NumPy thuần) với scikit-learn / scipy.
(Quy tắc 2: thư viện bên ngoài CHỈ được dùng trong thư mục tests/.)

Chạy:  python tests/test_gom_cum.py      (hoặc: pytest tests/test_gom_cum.py)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from models.gom_cum import (GomCumPhanCap, KMeansTuCaiDat, adjusted_rand_index, bang_cheo,
                            davies_bouldin_score, khop_cum_voi_nhan, silhouette_score, xay_cay_lien_ket)
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.metrics import davies_bouldin_score as sk_db
from sklearn.metrics import silhouette_score as sk_sil


def du_lieu(n=300, d=8, seed=0):
    """3 đám mây Gauss chồng lấn nhẹ + các chiều nhiễu, không có điểm trùng khoảng cách (tránh hòa)."""
    rng = np.random.default_rng(seed)
    tam = rng.normal(0, 3, size=(3, d))
    y = rng.integers(0, 3, size=n)
    return tam[y] + rng.normal(0, 1.0, size=(n, d)), y


def test_ari_khop_sklearn():
    rng = np.random.default_rng(1)
    for k1, k2 in [(3, 3), (3, 5), (2, 7), (4, 4)]:
        a, b = rng.integers(0, k1, 500), rng.integers(0, k2, 500)
        assert abs(adjusted_rand_index(a, b) - adjusted_rand_score(a, b)) < 1e-12


def test_ari_bat_bien_khi_doi_ten_cum():
    a = np.array([0, 0, 1, 1, 2, 2, 2])
    b = np.array([5, 5, 9, 9, 7, 7, 7])
    assert adjusted_rand_index(a, b) == 1.0


def test_silhouette_va_davies_bouldin_khop_sklearn():
    X, _ = du_lieu()
    for k in (2, 3, 6):
        nhan = KMeans(k, n_init=3, random_state=0).fit_predict(X)
        assert abs(silhouette_score(X, nhan) - sk_sil(X, nhan)) < 1e-9
        assert abs(davies_bouldin_score(X, nhan) - sk_db(X, nhan)) < 1e-9


def test_kmeans_khop_sklearn_tren_du_lieu_tach_tot():
    rng = np.random.default_rng(3)
    tam = np.array([[0, 0], [10, 0], [0, 10], [10, 10.0]])
    y = rng.integers(0, 4, 400)
    X = tam[y] + rng.normal(0, 0.5, (400, 2))
    toi = KMeansTuCaiDat(n_cum=4, n_init=10, seed=42).fit(X)
    sk = KMeans(4, n_init=10, random_state=0).fit(X)
    assert adjusted_rand_score(sk.labels_, toi.nhan_) == 1.0
    assert abs(toi.quan_tinh_ - sk.inertia_) / sk.inertia_ < 1e-6


def test_kmeans_quan_tinh_tren_du_lieu_chong_lan_khong_te_hon_sklearn():
    X, _ = du_lieu(n=600, d=20, seed=5)
    toi = KMeansTuCaiDat(n_cum=3, n_init=10, seed=42).fit(X)
    sk = KMeans(3, n_init=10, random_state=0).fit(X)
    assert toi.quan_tinh_ <= sk.inertia_ * 1.001


def test_phan_cap_cung_phan_hoach_voi_sklearn():
    X, _ = du_lieu()
    for lk in ("ward", "average", "complete", "single"):
        mo_hinh = GomCumPhanCap(lien_ket=lk).fit(X)
        for k in (2, 3, 5, 9):
            sk = AgglomerativeClustering(n_clusters=k, linkage=lk).fit_predict(X)
            assert adjusted_rand_score(sk, mo_hinh.cat(k)) == 1.0, (lk, k)


def test_do_cao_ward_khop_scipy():
    try:
        from scipy.cluster.hierarchy import linkage
    except ImportError:
        return
    X, _ = du_lieu(n=200)
    Z, _ = xay_cay_lien_ket(X, "ward")
    assert np.allclose(np.sort(Z[:, 2]), np.sort(linkage(X, "ward")[:, 2]), atol=1e-8)


def test_bang_cheo_va_khop():
    that = np.array([0, 0, 0, 1, 1, 2, 2, 2, 2])
    cum = np.array([1, 1, 0, 0, 0, 2, 2, 2, 1])
    bang, _, _ = bang_cheo(that, cum)
    assert bang.sum() == 9 and bang.shape == (3, 3)
    ghep, khop, ty_le = khop_cum_voi_nhan(bang)
    # cụm0->nhãn1 (2) + cụm1->nhãn0 (2) + cụm2->nhãn2 (3) = 7 mẫu khớp
    assert khop == 7 and abs(ty_le - 7 / 9) < 1e-12


if __name__ == "__main__":
    kiem_thu = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_")]
    for ten, ham in kiem_thu:
        ham()
        print(f"[ĐẠT] {ten}")
    print(f"Toàn bộ {len(kiem_thu)} kiểm thử đạt.")
