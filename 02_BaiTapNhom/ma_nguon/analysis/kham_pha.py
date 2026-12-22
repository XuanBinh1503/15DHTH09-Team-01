# -*- coding: utf-8 -*-
import os
import glob
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Patch
from sklearn.datasets import fetch_openml
from sklearn.feature_selection import f_classif, mutual_info_classif

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

OUT_DIR = os.path.join("results", "hinh")
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9.5,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

CLASS_PALETTE = {0: "#1f77b4", 1: "#ff7f0e", 2: "#2ca02c"}
CLASS_COLORS_LIST = ["#1f77b4", "#ff7f0e", "#2ca02c"]
CLASS_NAMES = {
    0: "Lớp 0 (Tổ hợp h1 + h2)",
    1: "Lớp 1 (Tổ hợp h1 + h3)",
    2: "Lớp 2 (Tổ hợp h2 + h3)",
}


def load_clean_data():
    csv_files = sorted(glob.glob(os.path.join("data", "**", "*.csv"), recursive=True))
    df = None

    if csv_files:
        clean_files = [
            f for f in csv_files
            if "std" not in f.lower() and "scaled" not in f.lower()
        ]
        target_file = clean_files[0] if clean_files else csv_files[0]
        print(f"[INFO] Đang nạp dữ liệu từ: {target_file}")
        df = pd.read_csv(target_file)
    else:
        print("[INFO] Đang tải dữ liệu waveform-5000 từ OpenML...")
        dataset = fetch_openml(name="waveform-5000", version=1, as_frame=True)
        df = dataset.frame.copy()

    label_candidates = [c for c in df.columns if c.lower() in ["y", "target", "class", "label"]]
    target_col = label_candidates[0] if label_candidates else df.columns[-1]

    y = df[target_col].astype(int)
    feature_cols = [c for c in df.columns if c != target_col]

    X = df[feature_cols].astype(float).copy()
    if len(X.columns) == 40:
        X.columns = [f"x{i}" for i in range(1, 41)]
    feature_cols = list(X.columns)

    df_clean = X.copy()
    df_clean["y"] = y.values
    return df_clean, X, y, feature_cols


def plot_1_mean_waveform(X, y, feature_cols):
    fig, ax = plt.subplots(figsize=(11, 5))
    x_idx = np.arange(1, len(feature_cols) + 1)

    for cls in [0, 1, 2]:
        sub = X[y == cls]
        mean_vals = sub.mean(axis=0).values
        std_vals = sub.std(axis=0).values
        ax.plot(x_idx, mean_vals, marker="o", markersize=3.5, linewidth=2,
                color=CLASS_PALETTE[cls], label=CLASS_NAMES[cls])
        ax.fill_between(x_idx, mean_vals - std_vals, mean_vals + std_vals,
                        color=CLASS_PALETTE[cls], alpha=0.12)

    ax.axvline(21.5, color="#d62728", linestyle="--", linewidth=1.6)
    ax.axvspan(21.5, 40.5, color="#7f7f7f", alpha=0.08,
               label="Phân vùng 2: 19 đặc trưng nhiễu thuần túy (x22–x40)")
    ax.text(11, 5.4, "Phân vùng 1: Tín hiệu sóng thực\n(x1 – x21)",
            ha="center", fontsize=9.5, fontweight="bold", color="#222222")
    ax.text(31, 5.4, "Phân vùng 2: Nhiễu trắng N(0,1)\n(x22 – x40)",
            ha="center", fontsize=9.5, fontweight="bold", color="#555555")

    ax.set_title("Biểu đồ đường: Dạng sóng trung bình (±1 SD) của 40 đặc trưng theo 3 lớp nhãn")
    ax.set_xlabel("Chỉ số thuộc tính sóng (thứ tự điểm lấy mẫu: x1 → x40)")
    ax.set_ylabel("Biên độ tín hiệu trung bình")
    ax.set_xlim(0.5, 40.5)
    ax.set_ylim(-2.5, 6.2)
    ax.set_xticks(np.arange(1, 41, 2))
    ax.legend(loc="upper right", frameon=True)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "hinh1_dang_song_trung_binh.png"))
    plt.close()


def plot_2_class_distribution(y):
    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    counts = y.value_counts().sort_index()
    total = len(y)

    bars = ax.bar([f"Lớp {c}" for c in counts.index], counts.values,
                  color=[CLASS_PALETTE[c] for c in counts.index],
                  width=0.5, edgecolor="black", linewidth=0.8)

    for bar, cnt in zip(bars, counts.values):
        pct = cnt / total * 100
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 35,
                f"{cnt:,} mẫu\n({pct:.2f}%)", ha="center", va="bottom",
                fontweight="bold", fontsize=9.5)

    ax.axhline(total / 3, color="#d62728", linestyle="--", linewidth=1.3,
               label=f"Mức cân bằng lý tưởng ({total / 3:.1f} mẫu = 33,33%)")
    ax.set_title("Biểu đồ cột: Phân bố số lượng mẫu và mức độ cân bằng giữa 3 lớp")
    ax.set_xlabel("Nhãn phân lớp (Lớp 0, Lớp 1, Lớp 2)")
    ax.set_ylabel("Số lượng quan sát (số mẫu)")
    ax.set_ylim(0, max(counts.values) * 1.18)
    ax.legend(loc="lower right", frameon=True)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "hinh2_phan_bo_lop.png"))
    plt.close()


def plot_3_correlation_heatmap(X):
    fig, ax = plt.subplots(figsize=(10, 8.5))
    corr = X.corr(method="pearson")

    sns.heatmap(
        corr, cmap="RdBu_r", vmin=-1, vmax=1, center=0,
        square=True, linewidths=0, ax=ax,
        cbar_kws={"shrink": 0.78, "label": "Hệ số tương quan Pearson (r)"}
    )

    ax.axhline(21, color="black", linewidth=1.8, linestyle="--")
    ax.axvline(21, color="black", linewidth=1.8, linestyle="--")

    ticks = np.arange(0, 40, 2)
    ax.set_xticks(ticks + 0.5)
    ax.set_xticklabels([X.columns[i] for i in ticks], rotation=45, ha="right", fontsize=8)
    ax.set_yticks(ticks + 0.5)
    ax.set_yticklabels([X.columns[i] for i in ticks], rotation=0, fontsize=8)

    ax.set_title("Bản đồ nhiệt: Ma trận tương quan Pearson giữa 40 đặc trưng sóng")
    ax.set_xlabel("Các thuộc tính đặc trưng (x1 – x40)")
    ax.set_ylabel("Các thuộc tính đặc trưng (x1 – x40)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "hinh3_ma_tran_tuong_quan.png"))
    plt.close()


def plot_4_feature_variance(X, feature_cols):
    fig, ax = plt.subplots(figsize=(11, 4.8))
    variances = X.var(axis=0).values
    x_idx = np.arange(1, len(feature_cols) + 1)

    colors = ["#1f77b4" if i <= 21 else "#9e9e9e" for i in x_idx]
    ax.bar(x_idx, variances, color=colors, edgecolor="black", linewidth=0.5, width=0.72)

    ax.axhline(1.0, color="#d62728", linestyle="--", linewidth=1.4)
    ax.axvline(21.5, color="black", linestyle=":", linewidth=1.5)

    legend_elements = [
        Patch(facecolor="#1f77b4", edgecolor="black", label="21 đặc trưng tín hiệu gốc (x1–x21)"),
        Patch(facecolor="#9e9e9e", edgecolor="black", label="19 đặc trưng nhiễu thuần túy (x22–x40)"),
        plt.Line2D([0], [0], color="#d62728", linestyle="--", lw=1.4, label="Ngưỡng nhiễu chuẩn σ² = 1,0"),
    ]
    ax.legend(handles=legend_elements, loc="upper right", frameon=True)

    ax.set_title("Biểu đồ phương sai: Độ biến thiên (Variance) của 40 đặc trưng")
    ax.set_xlabel("Chỉ số thuộc tính sóng (x1 → x40)")
    ax.set_ylabel("Phương sai mẫu (đơn vị bình phương biên độ)")
    ax.set_xticks(np.arange(1, 41, 2))
    ax.set_xlim(0.2, 40.8)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "hinh4_phuong_sai_dac_trung.png"))
    plt.close()
    return pd.Series(variances, index=feature_cols)


def plot_5_boxplot_representative(df):
    selected = ["x7", "x11", "x15", "x30"]
    titles = [
        "x7 (Đỉnh sóng h3, t=7)",
        "x11 (Đỉnh sóng h1, t=11)",
        "x15 (Đỉnh sóng h2, t=15)",
        "x30 (Thuộc tính nhiễu đối chứng)",
    ]

    fig, axes = plt.subplots(1, 4, figsize=(13, 4.6), sharey=True)
    for ax, col, ttl in zip(axes, selected, titles):
        sns.boxplot(
            data=df, x="y", y=col, hue="y",
            order=[0, 1, 2], hue_order=[0, 1, 2],
            palette=CLASS_COLORS_LIST, width=0.5, fliersize=2.5,
            legend=False, ax=ax
        )
        ax.set_title(ttl, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Nhãn lớp")
        ax.set_ylabel("Biên độ tín hiệu" if ax == axes[0] else "")
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(["Lớp 0", "Lớp 1", "Lớp 2"])

    fig.suptitle("Biểu đồ hộp (Boxplot): Phân bố giá trị và ngoại lai của các đặc trưng tiêu biểu theo lớp",
                 fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "hinh5_boxplot_dac_trung.png"), bbox_inches="tight")
    plt.close()


def plot_6_kde_wave_peaks(df):
    selected = ["x7", "x15", "x35"]
    subtitles = [
        "Phân bố mật độ x7 (Đỉnh sóng h3)",
        "Phân bố mật độ x15 (Đỉnh sóng h2)",
        "Phân bố mật độ x35 (Nhiễu thuần túy N(0,1))",
    ]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4))
    for ax, col, sttl in zip(axes, selected, subtitles):
        for cls in [0, 1, 2]:
            vals = df[df["y"] == cls][col]
            sns.histplot(vals, kde=True, stat="density", bins=25, ax=ax,
                         color=CLASS_PALETTE[cls], alpha=0.22, linewidth=1.8,
                         label=f"Lớp {cls}")
        ax.set_title(sttl, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Giá trị biên độ")
        ax.set_ylabel("Mật độ xác suất (KDE)" if ax == axes[0] else "")
        ax.legend(frameon=True)

    fig.suptitle("Biểu đồ mật độ (Histogram & KDE): So sánh phân bố xác suất giữa đỉnh sóng và nhiễu",
                 fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "hinh6_kde_dinh_song.png"), bbox_inches="tight")
    plt.close()


def feature_screening_and_scatter_2d(df, X, y, feature_cols):
    f_scores, p_values = f_classif(X, y)
    mi_scores = mutual_info_classif(X, y, random_state=RANDOM_STATE)

    ranking_df = pd.DataFrame({
        "Dac_trung": feature_cols,
        "Chi_so_cot": np.arange(1, len(feature_cols) + 1),
        "ANOVA_F_score": f_scores,
        "p_value": p_values,
        "Mutual_Info": mi_scores,
    }).sort_values(by="ANOVA_F_score", ascending=False).reset_index(drop=True)

    top1_feat = ranking_df.loc[0, "Dac_trung"]
    top2_feat = ranking_df.loc[1, "Dac_trung"]
    top1_f = ranking_df.loc[0, "ANOVA_F_score"]
    top2_f = ranking_df.loc[1, "ANOVA_F_score"]

    fig, ax = plt.subplots(figsize=(8.8, 6.5))

    for cls in [0, 1, 2]:
        sub = df[df["y"] == cls]
        ax.scatter(
            sub[top1_feat], sub[top2_feat],
            c=CLASS_PALETTE[cls], label=CLASS_NAMES[cls],
            alpha=0.45, s=22, edgecolors="none"
        )
        sns.kdeplot(
            x=sub[top1_feat], y=sub[top2_feat],
            levels=[0.35, 0.7], color=CLASS_PALETTE[cls],
            linewidths=1.4, ax=ax
        )
        cx, cy = sub[top1_feat].mean(), sub[top2_feat].mean()
        ax.scatter(cx, cy, c=CLASS_PALETTE[cls], s=180, marker="X",
                   edgecolors="black", linewidths=1.5, zorder=10)
        ax.annotate(
            f"Tâm Lớp {cls}\n({cx:.2f}, {cy:.2f})",
            xy=(cx, cy), xytext=(cx + 0.35, cy + 0.35),
            fontsize=8.5, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=CLASS_PALETTE[cls], alpha=0.9)
        )

    ax.set_title(
        f"Biểu đồ phân tán 2D tối ưu: {top1_feat} (F={top1_f:.1f}) vs {top2_feat} (F={top2_f:.1f})",
        fontsize=11.5, fontweight="bold"
    )
    ax.set_xlabel(f"Đặc trưng {top1_feat} — ANOVA F-score = {top1_f:.2f}")
    ax.set_ylabel(f"Đặc trưng {top2_feat} — ANOVA F-score = {top2_f:.2f}")
    ax.legend(loc="upper right", frameon=True, markerscale=1.5)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "hinh7_scatter_2d_toi_uu.png"))
    plt.close()

    return ranking_df


def main():
    df, X, y, feature_cols = load_clean_data()
    print(f"[INFO] Kích thước dữ liệu: {df.shape[0]} dòng x {X.shape[1]} đặc trưng")

    plot_1_mean_waveform(X, y, feature_cols)
    plot_2_class_distribution(y)
    plot_3_correlation_heatmap(X)
    variances = plot_4_feature_variance(X, feature_cols)
    plot_5_boxplot_representative(df)
    plot_6_kde_wave_peaks(df)
    ranking_df = feature_screening_and_scatter_2d(df, X, y, feature_cols)

    stats_path = os.path.join("results", "thong_ke_eda.txt")
    with open(stats_path, "w", encoding="utf-8") as f:
        f.write("=== PHƯƠNG SAI TRUNG BÌNH ===\n")
        f.write(f"Phân vùng 1 (x1-x21): {variances.iloc[:21].mean():.4f}\n")
        f.write(f"Phân vùng 2 (x22-x40): {variances.iloc[21:].mean():.4f}\n\n")
        f.write("=== TOP 10 ĐẶC TRƯNG THEO ANOVA F-SCORE ===\n")
        f.write(ranking_df.head(10).to_string(index=False) + "\n")

    print(f"[DONE] Đã xuất 7 biểu đồ chuẩn 300 DPI vào '{OUT_DIR}/'")
    print(ranking_df.head(5).to_string(index=False))


if __name__ == "__main__":
    main()