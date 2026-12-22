import sys
from pathlib import Path
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score

base_dir = Path(__file__).resolve().parent.parent
sys.path.append(str(base_dir))

from models.kmeans import KMeansScratch
from models.giam_chieu import CustomPCA
from models.do_do import tinh_silhouette_score, tinh_adjusted_rand_index


def test_kmeans_scratch():
    print("[*] Đang kiểm thử KMeansScratch & đối chứng scikit-learn...")
    np.random.seed(42)
    c1 = np.random.randn(50, 10) + 5.0
    c2 = np.random.randn(50, 10) - 5.0
    X = np.vstack([c1, c2]).astype(np.float32)
    y_true = np.array([0] * 50 + [1] * 50)

    best_model = None
    best_inertia = np.inf
    for seed in range(10):
        m = KMeansScratch(n_clusters=2, random_state=seed)
        m.fit(X)
        if m.inertia_ < best_inertia:
            best_inertia = m.inertia_
            best_model = m

    sk_km = KMeans(n_clusters=2, n_init=10, random_state=42).fit(X)

    assert best_model.labels_.shape[0] == 100, "Lỗi kích thước nhãn dự đoán!"
    assert best_model.cluster_centers_.shape == (2, 10), "Lỗi kích thước tâm cụm!"
    assert best_inertia > 0, "Quán tính phải là số dương!"
    assert abs(best_inertia - sk_km.inertia_) <= 1e-2 * sk_km.inertia_, (
        f"Quán tính lệch quá lớn so với sklearn: {best_inertia} vs {sk_km.inertia_}"
    )

    sil_scratch = tinh_silhouette_score(X, best_model.labels_)
    sil_sk = silhouette_score(X, best_model.labels_)
    ari_scratch = tinh_adjusted_rand_index(y_true, best_model.labels_)
    ari_sk = adjusted_rand_score(y_true, best_model.labels_)

    print(f"  • Inertia (Scratch vs Sklearn): {best_inertia:.4f} vs {sk_km.inertia_:.4f}")
    print(f"  • Silhouette (Scratch vs Sklearn): {sil_scratch:.6f} vs {sil_sk:.6f}")
    print(f"  • ARI (Scratch vs Sklearn): {ari_scratch:.6f} vs {ari_sk:.6f}")

    assert abs(sil_scratch - sil_sk) < 1e-6, "Silhouette tự viết không khớp sklearn!"
    assert abs(ari_scratch - ari_sk) < 1e-9, "ARI tự viết không khớp sklearn!"
    assert sil_scratch > 0.5 and ari_scratch > 0.8
    print("[+] Kiểm thử KMeansScratch & độ đo THÀNH CÔNG!")


def test_custom_pca():
    print("[*] Đang kiểm thử CustomPCA (SVD vs Gram vs Sklearn)...")
    rng = np.random.default_rng(42)
    X = rng.normal(size=(60, 120))  # n < p giống bài toán HDLSS
    k = 10

    pca_svd = CustomPCA(n_components=k)
    pca_svd.fit_svd(X)

    pca_gram = CustomPCA(n_components=k)
    pca_gram.fit_gram(X)

    sk_pca = PCA(n_components=k, svd_solver="full").fit(X)

    # Kiểm tra trực chuẩn và không gian con (trị tuyệt đối tích vô hướng của các trục)
    sim_svd_sk = np.abs(np.sum(pca_svd.components_ * sk_pca.components_, axis=1))
    sim_gram_svd = np.abs(np.sum(pca_gram.components_ * pca_svd.components_, axis=1))

    assert np.all(sim_svd_sk > 1.0 - 1e-6), f"SVD không khớp sklearn: {sim_svd_sk}"
    assert np.all(sim_gram_svd > 1.0 - 1e-6), f"Gram không khớp SVD: {sim_gram_svd}"

    Z_gram = pca_gram.transform(X)
    X_rec = pca_gram.inverse_transform(Z_gram)
    assert Z_gram.shape == (60, k)
    assert X_rec.shape == X.shape
    print(f"  • Độ khớp trục nhỏ nhất (Gram vs SVD): {sim_gram_svd.min():.8f}")
    print("[+] Kiểm thử CustomPCA THÀNH CÔNG!")


if __name__ == "__main__":
    test_kmeans_scratch()
    test_custom_pca()
