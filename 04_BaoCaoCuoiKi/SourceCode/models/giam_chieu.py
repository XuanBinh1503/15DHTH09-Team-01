import numpy as np
import time

class CustomPCA:
    def __init__(self, n_components):
        self.n_components = n_components
        self.components_ = None
        self.mean_ = None

    def fit_svd(self, X):
        """Cách 1: Tính PCA bằng phân rã SVD truyền thống"""
        self.mean_ = np.mean(X, axis=0)
        X_centered = X - self.mean_
        
        start_time = time.time()
        U, S, Vt = np.linalg.svd(X_centered, full_matrices=False)
        end_time = time.time()
        
        self.components_ = Vt[:self.n_components]
        return end_time - start_time

    def fit_gram(self, X):
        """Cách 2: Tính PCA bằng thủ thuật Ma trận Gram (đã chống chia cho 0)"""
        self.mean_ = np.mean(X, axis=0)
        X_centered = X - self.mean_
        
        start_time = time.time()
        Gram = np.dot(X_centered, X_centered.T)
        eigenvalues, U = np.linalg.eigh(Gram)
        
        idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[idx]
        U = U[:, idx]
        
        S = np.sqrt(np.maximum(eigenvalues, 0))
        U_k = U[:, :self.n_components]
        S_k = S[:self.n_components]
        
        S_k_safe = np.where(S_k > 1e-10, S_k, 1.0)
        Vt_k = np.dot(X_centered.T, U_k) / S_k_safe
        for i in range(self.n_components):
            if S_k[i] <= 1e-10:
                Vt_k[:, i] = 0.0
                
        end_time = time.time()
        self.components_ = Vt_k.T
        return end_time - start_time

    def transform(self, X):
        """Chiếu dữ liệu X xuống không gian k thành phần chính."""
        return np.dot(np.asarray(X, dtype=np.float64) - self.mean_, self.components_.T)

    def inverse_transform(self, Z):
        """Dựng ngược dữ liệu từ không gian k chiều về không gian gốc."""
        return np.dot(Z, self.components_) + self.mean_