"""Trích đặc trưng + suy luận thuần NumPy cho trang Phân tích ảnh (dùng chung với huan_luyen.py)."""
import io
import numpy as np
from PIL import Image

CLASSES = ["cloudy", "foggy", "rainy", "shine", "sunrise"]
FEATS = ["Độ sáng trung bình", "Độ tương phản (độ lệch chuẩn sáng)", "Độ bão hòa màu", "Mật độ chi tiết/cạnh",
         "Tỷ lệ điểm ảnh ấm (đỏ/cam)", "Tỷ lệ điểm ảnh xanh dương", "Phần trên sáng hơn phần dưới",
         "Tỷ lệ vùng tối", "Tỷ lệ vùng chói", "Kênh đỏ (R)", "Kênh xanh lá (G)", "Kênh xanh dương (B)"]
N_PCA = 50
N_HAND = len(FEATS)
HSV_BINS = 16
CLIP_Z = 3.0


def to64(img: Image.Image):
    return np.asarray(img.convert("RGB").resize((64, 64), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0


def hand_features(x):
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    gray = 0.299 * r + 0.587 * g + 0.114 * b
    mx, mn = x.max(-1), x.min(-1)
    sat = np.where(mx > 1e-6, (mx - mn) / np.maximum(mx, 1e-6), 0)
    edge = (np.abs(np.diff(gray, axis=0)).mean() + np.abs(np.diff(gray, axis=1)).mean()) / 2
    return np.array([gray.mean(), gray.std(), sat.mean(), edge, (r > b + 0.1).mean(), ((b > r + 0.05) & (b >= g)).mean(),
                     gray[:21].mean() - gray[43:].mean(), (gray < 0.25).mean(), (gray > 0.8).mean(),
                     r.mean(), g.mean(), b.mean()], dtype=np.float64)


def hsv_hist(x, bins=HSV_BINS):
    """Trích biểu đồ màu HSV (3 * bins chiều) chuẩn hóa tổng bằng 1."""
    u8 = np.clip(x * 255.0, 0, 255).astype(np.uint8)
    hsv = np.asarray(Image.fromarray(u8).convert("HSV"), dtype=np.float32) / 255.0
    h = np.histogram(hsv[..., 0], bins=bins, range=(0.0, 1.0))[0]
    s = np.histogram(hsv[..., 1], bins=bins, range=(0.0, 1.0))[0]
    v = np.histogram(hsv[..., 2], bins=bins, range=(0.0, 1.0))[0]
    vec = np.concatenate([h, s, v]).astype(np.float64)
    return vec / (vec.sum() + 1e-9)


class Model:
    def __init__(self, path):
        m = np.load(path, allow_pickle=False)
        self.__dict__.update({k: m[k] for k in m.files})
        self.acc = float(self.acc)
        self.hsv_bins = int(self.hsv_bins) if "hsv_bins" in m.files else 0
        self.clip_z = float(self.clip_z) if "clip_z" in m.files else 0.0

    def feats(self, x):
        z = (x.reshape(-1) - self.mean) @ self.comp.T
        h = hand_features(x)
        if self.hsv_bins > 0:
            hv = hsv_hist(x, bins=self.hsv_bins)
            return z, h, np.concatenate([z, h, hv])
        return z, h, np.concatenate([z, h])

    def predict(self, img: Image.Image):
        x = to64(img)
        z, h, f = self.feats(x)
        s = (f - self.mu) / self.sd
        if self.clip_z > 0:
            s = np.clip(s, -self.clip_z, self.clip_z)
        logit = s @ self.W.T + self.b
        p = np.exp(logit - logit.max()); p /= p.sum()
        order = np.argsort(-p); top, sec = int(order[0]), int(order[1])
        contrib = (self.W[top] - self.W[sec]) * s              # đóng góp vào chênh lệch top vs hạng 2
        hand_c = contrib[N_PCA:N_PCA + N_HAND]
        reasons = [{"name": FEATS[j], "value": float(h[j]), "top_mean": float(self.cmean[top, j]),
                    "sec_mean": float(self.cmean[sec, j]), "contrib": float(hand_c[j])} for j in np.argsort(-hand_c)[:3]]
        d = ((self.Z - z) ** 2).sum(1)
        nn = [{"idx": int(i), "cls": CLASSES[int(self.y[i])]} for i in np.argsort(d)[:6]]
        return {"probs": {c: float(p[i]) for i, c in enumerate(CLASSES)}, "top": CLASSES[top], "second": CLASSES[sec],
                "reasons": reasons, "pca_contrib": float(contrib[:N_PCA].sum()), "margin": float(p[top] - p[sec]),
                "stats": [{"name": FEATS[j], "value": float(h[j]), "means": [float(v) for v in self.cmean[:, j]]} for j in range(N_HAND)],
                "neighbors": nn, "acc": self.acc}

    def predict_bytes(self, raw: bytes):
        return self.predict(Image.open(io.BytesIO(raw)))
