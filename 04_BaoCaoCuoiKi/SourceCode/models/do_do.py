import numpy as np

def tinh_silhouette_score(X, labels):
    """Tính Silhouette Score thuần NumPy."""
    X = np.asarray(X, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int64)
    n_samples = X.shape[0]
    
    unique_labels = np.unique(labels)
    if len(unique_labels) <= 1 or len(unique_labels) == n_samples:
        return 0.0

    X_sq = np.sum(X ** 2, axis=1, keepdims=True)
    dist_matrix = np.sqrt(np.maximum(X_sq + X_sq.T - 2 * np.dot(X, X.T), 0.0))

    s_i = np.zeros(n_samples)

    for i in range(n_samples):
        own_cluster = labels[i]
        own_mask = (labels == own_cluster)
        
        own_count = np.sum(own_mask)
        if own_count > 1:
            a_i = np.sum(dist_matrix[i, own_mask]) / (own_count - 1)
        else:
            a_i = 0.0

        b_i = np.inf
        for other_cluster in unique_labels:
            if other_cluster == own_cluster:
                continue
            other_mask = (labels == other_cluster)
            other_count = np.sum(other_mask)
            if other_count > 0:
                dist_to_other = np.sum(dist_matrix[i, other_mask]) / other_count
                if dist_to_other < b_i:
                    b_i = dist_to_other

        if max(a_i, b_i) > 0:
            s_i[i] = (b_i - a_i) / max(a_i, b_i)
        else:
            s_i[i] = 0.0

    return float(np.mean(s_i))


def tinh_adjusted_rand_index(y_true, y_pred):
    """Tính Adjusted Rand Index (ARI) thuần NumPy."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)

    classes = np.unique(y_true)
    clusters = np.unique(y_pred)

    contingency = np.zeros((len(classes), len(clusters)), dtype=np.int64)
    for c_idx, c in enumerate(classes):
        for k_idx, k in enumerate(clusters):
            contingency[c_idx, k_idx] = np.sum((y_true == c) & (y_pred == k))

    def nC2(val):
        return val * (val - 1) // 2

    sum_comb_ij = np.sum(nC2(contingency))
    sum_comb_a = np.sum(nC2(np.sum(contingency, axis=1)))
    sum_comb_b = np.sum(nC2(np.sum(contingency, axis=0)))

    n = len(y_true)
    total_comb = nC2(n)

    if total_comb == 0:
        return 1.0

    expected_index = (sum_comb_a * sum_comb_b) / total_comb
    max_index = (sum_comb_a + sum_comb_b) / 2.0

    denominator = max_index - expected_index
    if denominator == 0:
        return 1.0

    ari = (sum_comb_ij - expected_index) / denominator
    return float(ari)