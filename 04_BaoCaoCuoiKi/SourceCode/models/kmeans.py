import numpy as np

class KMeansScratch:
    """
    Thuật toán K-means thuần NumPy (Scratch Implementation).
    Bao gồm:
    -Khởi tạo tâm cụm K-means++
    -Thuật toán Lloyd
    -Điều kiện hội tụ (tolerance / max_iter)
    -Tính Quán tính / Total In-cluster Sum of Squares (Inertia)
    """
    def __init__(self, n_clusters=5, max_iter=300, tol=1e-4, random_state=42):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.cluster_centers_ = None
        self.labels_ = None
        self.inertia_ = None
        self.n_iter_ = 0

    def _init_kmeans_plus_plus(self, X):
        np.random.seed(self.random_state)
        n_samples, n_features = X.shape
        centers = np.empty((self.n_clusters, n_features), dtype=X.dtype)
        
        first_idx = np.random.randint(0, n_samples)
        centers[0] = X[first_idx]
        
        dist_sq = np.full(n_samples, np.inf)
        
        for i in range(1, self.n_clusters):
            prev_center = centers[i - 1]
            new_dist_sq = np.sum((X - prev_center) ** 2, axis=1)
            dist_sq = np.minimum(dist_sq, new_dist_sq)
            
            probs = dist_sq / np.sum(dist_sq)
            cumulative_probs = np.cumsum(probs)
            r = np.random.rand()
            
            next_idx = np.searchsorted(cumulative_probs, r)
            next_idx = min(next_idx, n_samples - 1)
            centers[i] = X[next_idx]
            
        return centers

    def _calc_distances_sq(self, X, centers):
        X_sq = np.sum(X ** 2, axis=1, keepdims=True)
        C_sq = np.sum(centers ** 2, axis=1, keepdims=True).T
        dist_sq = X_sq + C_sq - 2 * np.dot(X, centers.T)
        return np.maximum(dist_sq, 0.0)

    def fit(self, X):
        X = np.asarray(X, dtype=np.float32)
        n_samples = X.shape[0]
        
        self.cluster_centers_ = self._init_kmeans_plus_plus(X)
        
        for iteration in range(self.max_iter):
            self.n_iter_ = iteration + 1
            
            dist_sq = self._calc_distances_sq(X, self.cluster_centers_)
            labels = np.argmin(dist_sq, axis=1)
            
            new_centers = np.zeros_like(self.cluster_centers_)
            for k in range(self.n_clusters):
                cluster_mask = (labels == k)
                if np.sum(cluster_mask) > 0:
                    new_centers[k] = np.mean(X[cluster_mask], axis=0)
                else:
                    new_centers[k] = X[np.random.randint(0, n_samples)]
            
            center_shift = np.sum((new_centers - self.cluster_centers_) ** 2)
            self.cluster_centers_ = new_centers
            self.labels_ = labels
            
            if center_shift <= self.tol:
                break
                
        final_dist_sq = self._calc_distances_sq(X, self.cluster_centers_)
        self.inertia_ = float(np.sum(np.min(final_dist_sq, axis=1)))
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=np.float32)
        dist_sq = self._calc_distances_sq(X, self.cluster_centers_)
        return np.argmin(dist_sq, axis=1)


def chay_nhieu_seed_ve_quan_tinh(X, k_range=range(2, 10), seeds=[42, 100, 2026]):
    results = {}
    for k in k_range:
        inertias = []
        for seed in seeds:
            model = KMeansScratch(n_clusters=k, random_state=seed)
            model.fit(X)
            inertias.append(model.inertia_)
        results[k] = {
            "mean_inertia": np.mean(inertias),
            "min_inertia": np.min(inertias),
            "all_inertias": inertias
        }
    return results