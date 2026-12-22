"""Huấn luyện bộ phân loại cho Demo App (chạy 1 lần, cần scikit-learn): python app/huan_luyen.py [data_weather.npz]"""
import sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score

APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR))
from phan_tich import hand_features, hsv_hist, N_PCA, N_HAND, HSV_BINS, CLIP_Z

npz_path = Path(sys.argv[1]) if len(sys.argv) > 1 else APP_DIR.parent / "data" / "data_weather.npz"
d = np.load(npz_path, allow_pickle=True)
X, y, names = d["X"].astype(np.float64), d["y"], d["filenames"]
tr, te = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=42)

mean = X[tr].mean(0)
Xc = X[tr] - mean
w, U = np.linalg.eigh(Xc @ Xc.T)
o = np.argsort(w)[::-1][:N_PCA]
comp = ((Xc.T @ U[:, o]) / np.sqrt(np.maximum(w[o], 1e-12))).T


def F(idx):
    z = (X[idx] - mean) @ comp.T
    h = np.array([hand_features(X[i].reshape(64, 64, 3)) for i in idx])
    hv = np.array([hsv_hist(X[i].reshape(64, 64, 3), bins=HSV_BINS) for i in idx])
    return np.hstack([z, h, hv])


Ftr, Fte = F(tr), F(te)
mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-9
Str = np.clip((Ftr - mu) / sd, -CLIP_Z, CLIP_Z)
Ste = np.clip((Fte - mu) / sd, -CLIP_Z, CLIP_Z)

best = max(
    [0.003, 0.01, 0.03, 0.1, 0.3],
    key=lambda C: cross_val_score(LogisticRegression(C=C, max_iter=3000), Str, y[tr], cv=5).mean(),
)
clf = LogisticRegression(C=best, max_iter=3000).fit(Str, y[tr])
acc = clf.score(Ste, y[te])
print("C =", best, "| độ chính xác tập kiểm tra =", round(acc, 4), "| hsv_bins =", HSV_BINS, "| clip_z =", CLIP_Z)

Fall = F(np.arange(len(y)))
cmean = np.array([Fall[y == c][:, N_PCA:N_PCA + N_HAND].mean(0) for c in range(5)])
out_dir = APP_DIR / "data"
out_dir.mkdir(parents=True, exist_ok=True)
np.savez_compressed(
    out_dir / "model.npz",
    mean=mean.astype(np.float32),
    comp=comp.astype(np.float32),
    mu=mu,
    sd=sd,
    W=clf.coef_,
    b=clf.intercept_,
    cmean=cmean,
    Z=Fall[:, :N_PCA].astype(np.float32),
    y=y,
    acc=acc,
    hsv_bins=np.int64(HSV_BINS),
    clip_z=np.float64(CLIP_Z),
)
np.save(out_dir / "test_files.npy", names[te])
