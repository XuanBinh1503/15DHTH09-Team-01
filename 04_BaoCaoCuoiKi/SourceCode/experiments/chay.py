import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
from models.giam_chieu import CustomPCA

SEEDS = [42, 100, 2026, 7, 13, 99, 123, 256, 512, 999]  # 10 hạt giống theo quy chuẩn
K_CLUSTERS = 5

print("1. Đang nạp dữ liệu từ data/data_weather.npz...")
data = np.load(BASE_DIR / "data" / "data_weather.npz")
X = data["X"].astype(np.float64)
y = data["y"].astype(np.int64)
n_samples = len(y)

k_pca_values = [2, 5, 10, 20, 50, 100, 200, n_samples - 1]
print(f"\n2. Bắt đầu quét các mốc K PCA (10 seed): {k_pca_values}")
results = []

for k_pca in k_pca_values:
    print(f" -> Đang xử lý giảm chiều PCA xuống K = {k_pca}...")
    pca = CustomPCA(n_components=k_pca)
    pca.fit_gram(X)
    Z = pca.transform(X)

    ari_list, nmi_list, sil_list, time_list = [], [], [], []
    for seed in SEEDS:
        t0 = time.time()
        kmeans = KMeans(n_clusters=K_CLUSTERS, random_state=seed, n_init=10)
        preds = kmeans.fit_predict(Z)
        time_list.append(time.time() - t0)

        ari_list.append(adjusted_rand_score(y, preds))
        nmi_list.append(normalized_mutual_info_score(y, preds))
        sil_list.append(silhouette_score(Z, preds))

    results.append({
        "K_PCA": k_pca,
        "ARI": float(np.mean(ari_list)),
        "ARI_std": float(np.std(ari_list, ddof=1)),
        "NMI": float(np.mean(nmi_list)),
        "NMI_std": float(np.std(nmi_list, ddof=1)),
        "Silhouette": float(np.mean(sil_list)),
        "Silhouette_std": float(np.std(sil_list, ddof=1)),
        "Time_s": float(np.mean(time_list)),
    })

out_dir = BASE_DIR / "results"
out_dir.mkdir(parents=True, exist_ok=True)
pd.DataFrame(results).to_csv(out_dir / "quet_k_pca.csv", index=False)
print(f"\n=> Đã lưu kết quả (10 seed, kèm std) tại: {out_dir / 'quet_k_pca.csv'}")
