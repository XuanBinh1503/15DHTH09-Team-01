# ==============================================================================
# BÀI TẬP CÁ NHÂN HỌC MÁY - LỚP 15DHTH09
# HỌ VÀ TÊN: Quán Trần Tuyết Anh
# MSSV: 2045240013 | BỘ DỮ LIỆU: D70 
# ==============================================================================

import json
import os
import time
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    KFold,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
    validation_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings('ignore')

# Cố định hạt giống ngẫu nhiên bằng 4 chữ số cuối MSSV (0013 -> 13)
RANDOM_STATE = 13
np.random.seed(RANDOM_STATE)

# Cấu hình font hiển thị tiếng Việt sắc nét
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 150
sns.set_style('whitegrid')

OUTPUT_DIR = 'figures_2045240013'
os.makedirs(OUTPUT_DIR, exist_ok=True)

DATA_PATH = 'BTCN_2045240013.csv'
df = pd.read_csv(DATA_PATH)

# ==============================================================================
# PHẦN A. CHUẨN BỊ DỮ LIỆU VÀ KHÁM PHÁ (TIÊU CHÍ C1 + C2)
# ==============================================================================
print('=' * 70)
print('PHẦN A. CHUẨN BỊ DỮ LIỆU VÀ KHÁM PHÁ')
print('=' * 70)

n_rows_raw, n_cols_raw = df.shape
print(f'Kích thước file gốc: {n_rows_raw} hàng × {n_cols_raw} cột')
print('\nKiểu dữ liệu từng cột:')
print(df.dtypes)

# --- 1. Bảng kiểm kê chất lượng bắt buộc (tính trên FILE GỐC) ---
audit_rows = []
for col in df.columns:
    s = df[col]
    n_miss = int(s.isnull().sum())
    pct_miss = round(float(s.isnull().mean() * 100), 2)
    n_uniq = int(s.nunique(dropna=True))
    dtype_str = str(s.dtype)
    if pd.api.types.is_numeric_dtype(s):
        audit_rows.append({
            'col': col,
            'dtype': dtype_str,
            'missing': n_miss,
            'missing_pct': pct_miss,
            'nunique': n_uniq,
            'min': round(float(s.min()), 4) if n_uniq > 0 else None,
            'max': round(float(s.max()), 6) if n_uniq > 0 else None,
            'mean': round(float(s.mean()), 2) if n_uniq > 0 else None,
            'median': round(float(s.median()), 2) if n_uniq > 0 else None,
            'std': round(float(s.std()), 2) if n_uniq > 0 else None,
        })
    else:
        audit_rows.append({
            'col': col,
            'dtype': dtype_str,
            'missing': n_miss,
            'missing_pct': pct_miss,
            'nunique': n_uniq,
            'min': None, 'max': None, 'mean': None, 'median': None, 'std': None,
        })

audit_df = pd.DataFrame(audit_rows)
print('\n--- BẢNG KIỂM KÊ CHẤT LƯỢNG (FILE GỐC) ---')
print(audit_df.to_string(index=False))

duplicates_count = int(df.duplicated().sum())
print(f'\nTổng số bản ghi trùng lặp hoàn toàn: {duplicates_count}')

# Xoá bản ghi trùng lặp hoàn toàn
df_clean = df.drop_duplicates().copy()
n_rows_after_dedup = int(df_clean.shape[0])
print(f'Số hàng sau khi xoá trùng: {n_rows_after_dedup}')

missing_after_dedup = {k: int(v) for k, v in df_clean.isnull().sum().items() if v > 0}
print('Số ô khuyết sau khi xoá trùng:', missing_after_dedup)

# --- 2. Phát hiện ngoại lai bằng 2 cách (IQR và Z-score) ---
# Xét các cột số có hơn 2 giá trị khác nhau (vì cột nhị phân 0/1 không phù hợp quy tắc IQR)
numeric_cols_outliers = [
    c for c in df_clean.select_dtypes(include=[np.number]).columns
    if df_clean[c].nunique(dropna=True) > 2
]
outlier_rows = []
for col in numeric_cols_outliers:
    s = df_clean[col].dropna()
    q1 = float(s.quantile(0.25))
    q3 = float(s.quantile(0.75))
    iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    out_iqr = int(((s < low) | (s > high)).sum())

    mean_v = float(s.mean())
    std_v = float(s.std())
    out_z = int((np.abs((s - mean_v) / std_v) > 3).sum()) if std_v > 0 else 0
    same = 'Cùng kết luận' if out_iqr == out_z else 'Khác biệt'
    outlier_rows.append({
        'col': col,
        'q1': round(q1, 2),
        'q3': round(q3, 2),
        'iqr': round(iqr, 2),
        'out_iqr': out_iqr,
        'out_z': out_z,
        'compare': same,
    })

outlier_df = pd.DataFrame(outlier_rows)
print('\n--- BẢNG PHÁT HIỆN NGOẠI LAI (SAU XOÁ TRÙNG, TRƯỚC XỬ LÝ GIÁ TRỊ LẠ) ---')
print(outlier_df.to_string(index=False))

# Ghi nhận chi tiết giá trị không hợp lệ ở Scholarship
weird_schol = df_clean[df_clean['Scholarship'] > 1][['AppointmentID', 'Age', 'Scholarship', 'nhan']]
print('\nGiá trị bất thường cột Scholarship:')
print(weird_schol.to_string(index=False))
weird_schol_val = float(weird_schol['Scholarship'].iloc[0]) if len(weird_schol) > 0 else None

# Kiểm tra Handcap
handcap_counts = {int(k): int(v) for k, v in df_clean['Handcap'].value_counts().sort_index().items()}
print('Phân bố Handcap (sau xoá trùng):', handcap_counts)

# --- 3. Xử lý dữ liệu ---
# Đặt giá trị bất thường Scholarship = 8.905528 (> 1) về 1 (giả định lỗi nhân hệ số)
df_clean.loc[df_clean['Scholarship'] > 1, 'Scholarship'] = 1.0

# Làm sạch dấu nháy đơn dư ở cột Neighbourhood (giữ nguyên NaN để Pipeline xử lý đúng)
df_clean['Neighbourhood'] = df_clean['Neighbourhood'].str.strip("'")

# Tạo đặc trưng thời gian (chuẩn hoá về đầu ngày khi tính WaitingDays để lịch hẹn cùng ngày = 0)
df_clean['ScheduledDay_dt'] = pd.to_datetime(df_clean['ScheduledDay'], errors='coerce')
df_clean['AppointmentDay_dt'] = pd.to_datetime(df_clean['AppointmentDay'], errors='coerce')
df_clean['WaitingDays'] = (
    df_clean['AppointmentDay_dt'].dt.normalize() - df_clean['ScheduledDay_dt'].dt.normalize()
).dt.days
# Dùng mốc Unix epoch cố định (1970-01-01 UTC) để không phụ thuộc min của toàn bộ dữ liệu
EPOCH = pd.Timestamp('1970-01-01', tz='UTC')
df_clean['ScheduledTimestamp'] = (df_clean['ScheduledDay_dt'] - EPOCH).dt.total_seconds()

n_rows_final = int(df_clean.shape[0])
wd_min = int(df_clean['WaitingDays'].min())
wd_max = int(df_clean['WaitingDays'].max())
wd_same_day = int((df_clean['WaitingDays'] == 0).sum())
print(f'\nSố hàng còn lại sau xử lý: {n_rows_final}')
print(f'WaitingDays (đã chuẩn hoá ngày): min={wd_min}, max={wd_max}, số lịch hẹn cùng ngày (=0): {wd_same_day}')

# --- 4. Đánh giá tương quan giữa các đặc trưng ---
corr_cols = [
    'AppointmentID', 'Age', 'Scholarship', 'Hipertension', 'Diabetes',
    'Handcap', 'SMS_received', 'WaitingDays', 'ScheduledTimestamp'
]
corr_matrix = df_clean[corr_cols].corr()
upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
strong_corr_rows = []
for col in upper_tri.columns:
    for row in upper_tri.index[upper_tri[col].abs() > 0.5]:
        strong_corr_rows.append({
            'col1': row,
            'col2': col,
            'corr': round(float(corr_matrix.loc[row, col]), 4)
        })
strong_corr_rows.sort(key=lambda x: abs(x['corr']), reverse=True)
print('\n--- CẶP TƯƠNG QUAN MẠNH (|r| > 0.5) ---')
print(pd.DataFrame(strong_corr_rows).to_string(index=False))

# Hình 1: Heatmap ma trận tương quan (Tiêu chí C2)
fig, ax = plt.subplots(figsize=(9.2, 7.0))
labels_vi = [
    'AppointmentID', 'Age\n(Tuổi)', 'Scholarship\n(Trợ cấp)', 'Hipertension\n(Huyết áp)',
    'Diabetes\n(Tiểu đường)', 'Handcap\n(Khuyết tật)', 'SMS_received\n(Nhận SMS)',
    'WaitingDays\n(Ngày chờ)', 'ScheduledTS\n(Thời điểm đặt)'
]
mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
sns.heatmap(
    corr_matrix,
    mask=mask,
    annot=True,
    fmt='.3f',
    cmap='RdBu_r',
    vmin=-1, vmax=1,
    center=0,
    square=True,
    linewidths=0.6,
    cbar_kws={'label': 'Hệ số tương quan Pearson (r)', 'shrink': 0.8},
    xticklabels=labels_vi,
    yticklabels=labels_vi,
    annot_kws={'size': 7.8},
    ax=ax
)
ax.set_title('Ma trận tương quan Pearson giữa các biến số', fontsize=13, fontweight='bold', pad=12)
ax.set_xlabel('Biến số', fontsize=10, fontweight='bold')
ax.set_ylabel('Biến số', fontsize=10, fontweight='bold')
plt.xticks(rotation=35, ha='right', fontsize=8.5)
plt.yticks(rotation=0, fontsize=8.5)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'hinh1_tuong_quan.png'), dpi=300, bbox_inches='tight')
plt.close()

# --- 5. Bốn biểu đồ khám phá khác loại nhau (Tiêu chí C1) ---
nhan_counts = df_clean['nhan'].value_counts().reindex(['No', 'Yes'])
age_no_med = float(df_clean.loc[df_clean['nhan'] == 'No', 'Age'].median())
age_yes_med = float(df_clean.loc[df_clean['nhan'] == 'Yes', 'Age'].median())
sms_nhan = pd.crosstab(df_clean['SMS_received'], df_clean['nhan'], normalize='index') * 100
sms_nhan = sms_nhan[['No', 'Yes']]
sms0_yes_pct = float(sms_nhan.loc[0.0, 'Yes'])
sms1_yes_pct = float(sms_nhan.loc[1.0, 'Yes'])

fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.4))

# (1) Histogram: Độ tuổi
axes[0, 0].hist(df_clean['Age'].dropna(), bins=25, color='#3B82F6', edgecolor='white', linewidth=0.7)
axes[0, 0].axvline(df_clean['Age'].mean(), color='#DC2626', linestyle='--', linewidth=1.6,
                   label=f"Trung bình: {df_clean['Age'].mean():.1f} tuổi")
axes[0, 0].axvline(df_clean['Age'].median(), color='#059669', linestyle='-.', linewidth=1.6,
                   label=f"Trung vị: {df_clean['Age'].median():.1f} tuổi")
axes[0, 0].set_title('1. Histogram: Phân phối độ tuổi bệnh nhân', fontsize=11, fontweight='bold')
axes[0, 0].set_xlabel('Độ tuổi (tuổi)', fontsize=10)
axes[0, 0].set_ylabel('Tần suất (số lịch hẹn)', fontsize=10)
axes[0, 0].legend(fontsize=8.5)

# (2) Bar chart: Trạng thái đến khám (nhan)
bars = axes[0, 1].bar(
    ['Có đến khám (No)', 'Vắng mặt (Yes)'],
    nhan_counts.values,
    color=['#10B981', '#EF4444'],
    width=0.58,
    edgecolor='white'
)
for b in bars:
    h = b.get_height()
    pct = h / len(df_clean) * 100
    axes[0, 1].text(b.get_x() + b.get_width() / 2, h + 40, f'{int(h)} ({pct:.1f}%)',
                    ha='center', va='bottom', fontsize=9.5, fontweight='bold')
axes[0, 1].set_ylim(0, nhan_counts.max() * 1.18)
axes[0, 1].set_title('2. Biểu đồ cột: Thống kê biến mục tiêu (nhan)', fontsize=11, fontweight='bold')
axes[0, 1].set_xlabel('Trạng thái đến khám', fontsize=10)
axes[0, 1].set_ylabel('Số lượng lịch hẹn (lượt)', fontsize=10)

# (3) Boxplot: Độ tuổi theo trạng thái đến khám
df_plot_box = df_clean[['nhan', 'Age']].copy()
df_plot_box['Trạng thái'] = df_plot_box['nhan'].map({'No': 'Có đến khám (No)', 'Yes': 'Vắng mặt (Yes)'})
sns.boxplot(
    x='Trạng thái', y='Age', hue='Trạng thái',
    data=df_plot_box,
    order=['Có đến khám (No)', 'Vắng mặt (Yes)'],
    palette={'Có đến khám (No)': '#6EE7B7', 'Vắng mặt (Yes)': '#FCA5A5'},
    legend=False,
    ax=axes[1, 0]
)
axes[1, 0].text(0, age_no_med + 2.5, f'Trung vị: {age_no_med:.0f}', ha='center', fontsize=8.5, fontweight='bold', color='#065F46')
axes[1, 0].text(1, age_yes_med + 2.5, f'Trung vị: {age_yes_med:.0f}', ha='center', fontsize=8.5, fontweight='bold', color='#991B1B')
axes[1, 0].set_title('3. Boxplot: Độ tuổi theo trạng thái đến khám', fontsize=11, fontweight='bold')
axes[1, 0].set_xlabel('Trạng thái đến khám (nhan)', fontsize=10)
axes[1, 0].set_ylabel('Độ tuổi (tuổi)', fontsize=10)

# (4) Stacked bar chart: Tỷ lệ vắng mặt theo SMS_received
sms_plot = sms_nhan.copy()
sms_plot.index = ['Không nhận SMS (0)', 'Có nhận SMS (1)']
sms_plot.plot(
    kind='bar', stacked=True, ax=axes[1, 1],
    color=['#60A5FA', '#F59E0B'], width=0.52, edgecolor='white', rot=0
)
for i, idx in enumerate(sms_plot.index):
    v_no = sms_plot.loc[idx, 'No']
    v_yes = sms_plot.loc[idx, 'Yes']
    axes[1, 1].text(i, v_no / 2, f'{v_no:.1f}%', ha='center', va='center', fontsize=9.5, fontweight='bold', color='white')
    axes[1, 1].text(i, v_no + v_yes / 2, f'{v_yes:.1f}%', ha='center', va='center', fontsize=9.5, fontweight='bold', color='#1F2937')
axes[1, 1].set_ylim(0, 122)
axes[1, 1].set_title('4. Biểu đồ cột chồng: Tỷ lệ vắng mặt theo SMS nhắc hẹn', fontsize=11, fontweight='bold')
axes[1, 1].set_xlabel('Trạng thái nhận SMS nhắc hẹn', fontsize=10)
axes[1, 1].set_ylabel('Tỷ lệ phần trăm (%)', fontsize=10)
axes[1, 1].legend(['Có đến khám (No)', 'Vắng mặt (Yes)'], title='Trạng thái', loc='upper center', ncol=2, fontsize=8.5, frameon=True)

plt.tight_layout(pad=2.0)
plt.savefig(os.path.join(OUTPUT_DIR, 'hinh2_4_bieu_do_eda.png'), dpi=300, bbox_inches='tight')
plt.close()

# ==============================================================================
# PHẦN B. HỒI QUY - BIẾN MỤC TIÊU: AppointmentID (TIÊU CHÍ C3)
# ==============================================================================
print('\n' + '=' * 70)
print('PHẦN B. HỒI QUY (MỤC TIÊU: AppointmentID)')
print('=' * 70)

reg_features = [
    'Gender', 'Age', 'Scholarship', 'Hipertension', 'Diabetes',
    'Handcap', 'SMS_received', 'WaitingDays', 'ScheduledTimestamp'
]
X_reg = df_clean[reg_features].copy()
X_reg['Gender'] = X_reg['Gender'].map({'F': 0, 'M': 1})
y_reg = df_clean['AppointmentID'].copy()

# Chia 80/20 với random_state = 13 (4 chữ số cuối MSSV)
X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(
    X_reg, y_reg, test_size=0.2, random_state=RANDOM_STATE
)
print(f'Tập huấn luyện hồi quy: {X_train_r.shape[0]} hàng | Tập kiểm tra: {X_test_r.shape[0]} hàng')

# Chuẩn hoá chỉ khớp trên tập huấn luyện
reg_preprocess = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler()),
])
X_train_r_scaled = reg_preprocess.fit_transform(X_train_r)
X_test_r_scaled = reg_preprocess.transform(X_test_r)

kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

alphas = [0.1, 1.0, 10.0, 100.0, 1000.0]
reg_specs = [('Linear Regression', LinearRegression())]
for a in alphas:
    reg_specs.append((f'Ridge (alpha={a})', Ridge(alpha=a, random_state=RANDOM_STATE)))
for a in alphas:
    reg_specs.append((f'Lasso (alpha={a})', Lasso(alpha=a, max_iter=10000, random_state=RANDOM_STATE)))

reg_results = []
reg_coefs = {}
lr_fitted = None

for name, model in reg_specs:
    pipe_cv = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('model', model)
    ])
    cv_r2 = cross_val_score(pipe_cv, X_train_r, y_train_r, cv=kf, scoring='r2')

    t0 = time.perf_counter()
    model.fit(X_train_r_scaled, y_train_r)
    t_train = time.perf_counter() - t0

    y_pred = model.predict(X_test_r_scaled)
    mse = float(mean_squared_error(y_test_r, y_pred))
    rmse = float(np.sqrt(mse))
    mae = float(mean_absolute_error(y_test_r, y_pred))
    r2 = float(r2_score(y_test_r, y_pred))
    n_zero = int(np.sum(np.abs(model.coef_) < 1e-6)) if 'Lasso' in name else None

    reg_results.append({
        'model': name,
        'mse': mse,
        'rmse': rmse,
        'mae': mae,
        'r2': r2,
        'cv_r2_mean': float(cv_r2.mean()),
        'cv_r2_std': float(cv_r2.std()),
        'lasso_zeros': n_zero,
        'train_time': float(t_train),
    })
    if name in ['Linear Regression', 'Ridge (alpha=100.0)', 'Ridge (alpha=1000.0)', 'Lasso (alpha=100.0)', 'Lasso (alpha=1000.0)']:
        reg_coefs[name] = {feat: round(float(c), 2) for feat, c in zip(reg_features, model.coef_)}
    if name == 'Linear Regression':
        lr_fitted = model

reg_df = pd.DataFrame(reg_results)
print('\n--- BẢNG KẾT QUẢ HỒI QUY (TẬP KIỂM TRA + CV 5-FOLD TRÊN TRAIN) ---')
print(reg_df.to_string(index=False))

print('\n--- HỆ SỐ CHUẨN HOÁ CỦA MỘT SỐ MÔ HÌNH HỒI QUY ---')
print(pd.DataFrame(reg_coefs).to_string())

# Kiểm chứng trực tiếp giả thuyết nhóm phần dư lớn do thiếu ScheduledDay
y_pred_lr = lr_fitted.predict(X_test_r_scaled)
residuals_lr = (y_test_r - y_pred_lr).values
miss_sd_mask = X_test_r['ScheduledTimestamp'].isna().values

n_miss_sd_test = int(miss_sd_mask.sum())
miss_mae = float(np.abs(residuals_lr[miss_sd_mask]).mean())
miss_rmse = float(np.sqrt(np.mean(residuals_lr[miss_sd_mask] ** 2)))
miss_max = float(np.abs(residuals_lr[miss_sd_mask]).max())
pres_mae = float(np.abs(residuals_lr[~miss_sd_mask]).mean())
pres_rmse = float(np.sqrt(np.mean(residuals_lr[~miss_sd_mask] ** 2)))
pres_max = float(np.abs(residuals_lr[~miss_sd_mask]).max())

print(f'\nKiểm chứng thiếu ScheduledDay trong tập kiểm tra: {n_miss_sd_test}/600 hàng')
print(f'  Nhóm thiếu ScheduledDay: MAE={miss_mae:,.2f}, RMSE={miss_rmse:,.2f}, Max|e|={miss_max:,.2f}')
print(f'  Nhóm đủ ScheduledDay:    MAE={pres_mae:,.2f}, RMSE={pres_rmse:,.2f}, Max|e|={pres_max:,.2f}')

# Hình 3: Giá trị thật vs Dự đoán & Biểu đồ phần dư (có tô màu riêng nhóm thiếu ScheduledDay)
fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2))

axes[0].scatter(
    y_test_r.values[~miss_sd_mask] / 1e6, y_pred_lr[~miss_sd_mask] / 1e6,
    alpha=0.45, s=22, color='#2563EB', label=f'Có ScheduledDay (n={int((~miss_sd_mask).sum())})'
)
axes[0].scatter(
    y_test_r.values[miss_sd_mask] / 1e6, y_pred_lr[miss_sd_mask] / 1e6,
    alpha=0.9, s=42, color='#EA580C', marker='D', edgecolors='black', linewidths=0.5,
    label=f'Thiếu ScheduledDay (n={n_miss_sd_test})'
)
lims = [min(y_test_r.min(), y_pred_lr.min()) / 1e6, max(y_test_r.max(), y_pred_lr.max()) / 1e6]
axes[0].plot(lims, lims, 'r--', linewidth=1.4, label='Đường lý tưởng (y = ŷ)')
axes[0].set_title('Thực tế vs Dự đoán (Linear Regression)', fontsize=11, fontweight='bold')
axes[0].set_xlabel('Giá trị thật AppointmentID (triệu)', fontsize=10)
axes[0].set_ylabel('Giá trị dự đoán AppointmentID (triệu)', fontsize=10)
axes[0].legend(fontsize=8.5, loc='upper left')

axes[1].scatter(
    y_pred_lr[~miss_sd_mask] / 1e6, residuals_lr[~miss_sd_mask] / 1e3,
    alpha=0.45, s=22, color='#7C3AED', label=f'Có ScheduledDay (RMSE = {pres_rmse/1e3:.2f}k)'
)
axes[1].scatter(
    y_pred_lr[miss_sd_mask] / 1e6, residuals_lr[miss_sd_mask] / 1e3,
    alpha=0.9, s=42, color='#EA580C', marker='D', edgecolors='black', linewidths=0.5,
    label=f'Thiếu ScheduledDay (RMSE = {miss_rmse/1e3:.2f}k)'
)
axes[1].axhline(0, color='red', linestyle='--', linewidth=1.4)
axes[1].set_title('Biểu đồ phần dư (Residual Plot)', fontsize=11, fontweight='bold')
axes[1].set_xlabel('Giá trị dự đoán AppointmentID (triệu)', fontsize=10)
axes[1].set_ylabel('Phần dư y − ŷ (nghìn đơn vị ID)', fontsize=10)
axes[1].legend(fontsize=8.5, loc='lower left')

plt.tight_layout(pad=1.8)
plt.savefig(os.path.join(OUTPUT_DIR, 'hinh3_hoi_quy_eval.png'), dpi=300, bbox_inches='tight')
plt.close()

# ==============================================================================
# PHẦN C. PHÂN LỚP - BIẾN MỤC TIÊU: nhan (TIÊU CHÍ C3)
# ==============================================================================
print('\n' + '=' * 70)
print('PHẦN C. PHÂN LỚP (MỤC TIÊU: nhan)')
print('=' * 70)

clf_num_cols = ['Age', 'Scholarship', 'Hipertension', 'Diabetes', 'Handcap', 'SMS_received', 'WaitingDays']
clf_cat_cols = ['Gender', 'Neighbourhood']
X_clf = df_clean[clf_num_cols + clf_cat_cols].copy()
y_clf = df_clean['nhan'].map({'Yes': 1, 'No': 0}).copy()

class_counts = y_clf.value_counts().sort_index()
class_props = y_clf.value_counts(normalize=True).sort_index()
p_yes = float(class_props[1])
baseline_all_yes_f1 = 2 * p_yes / (1 + p_yes)
print(f'Tỉ lệ lớp: No (0) = {class_counts[0]} ({class_props[0]*100:.2f}%), Yes (1) = {class_counts[1]} ({p_yes*100:.2f}%)')
print(f'Mốc luôn đoán "No": Accuracy = {class_props[0]*100:.2f}%, F1(Yes) = 0.0000')
print(f'Mốc luôn đoán "Yes": Accuracy = {p_yes*100:.2f}%, F1(Yes) = {baseline_all_yes_f1:.4f}')

# Chia phân tầng 80/20 (random_state = 13); tập kiểm tra giữ kín hoàn toàn đến bước đánh giá cuối
X_tr_c, X_te_c, y_tr_c, y_te_c = train_test_split(
    X_clf, y_clf, test_size=0.2, random_state=RANDOM_STATE, stratify=y_clf
)
print(f'Tập huấn luyện phân lớp: {X_tr_c.shape[0]} hàng | Tập kiểm tra: {X_te_c.shape[0]} hàng')

# ColumnTransformer đặt TRONG Pipeline: tránh rò rỉ dữ liệu & không tạo thứ tự giả cho Neighbourhood
def make_preprocessor():
    return ColumnTransformer([
        ('num', Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler()),
        ]), clf_num_cols),
        ('cat', Pipeline([
            ('imputer', SimpleImputer(strategy='constant', fill_value='MISSING')),
            ('ohe', OneHotEncoder(handle_unknown='ignore')),
        ]), clf_cat_cols),
    ])

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

# --- Quét Validation Curve trên X_tr_c TRƯỚC để chọn siêu tham số không rò rỉ tập kiểm tra ---
param_range = [1, 2, 3, 4, 6, 8, 10, 15, 20]
rf_vc_pipe = Pipeline([
    ('pre', make_preprocessor()),
    ('model', RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=RANDOM_STATE))
])

train_scores, val_scores = validation_curve(
    rf_vc_pipe, X_tr_c, y_tr_c,
    param_name='model__max_depth',
    param_range=param_range,
    cv=skf,
    scoring='f1',
    n_jobs=-1
)

vc_train_mean = train_scores.mean(axis=1)
vc_train_std = train_scores.std(axis=1)
vc_val_mean = val_scores.mean(axis=1)
vc_val_std = val_scores.std(axis=1)

best_idx = int(np.argmax(vc_val_mean))
best_depth = int(param_range[best_idx])
print(f'\n[Validation Curve - chỉ trên tập huấn luyện] Best max_depth = {best_depth} (CV F1 = {vc_val_mean[best_idx]:.4f} ± {vc_val_std[best_idx]:.4f})')

# --- Đánh giá các mô hình phân lớp (2 họ thuật toán: Tuyến tính & Tập hợp cây) ---
clf_specs = {
    'Logistic Regression': LogisticRegression(
        random_state=RANDOM_STATE, max_iter=1000, class_weight='balanced'
    ),
    'Random Forest (mặc định)': RandomForestClassifier(
        random_state=RANDOM_STATE, n_estimators=100, class_weight='balanced'
    ),
    f'Random Forest (max_depth={best_depth})': RandomForestClassifier(
        random_state=RANDOM_STATE, n_estimators=100, max_depth=best_depth, class_weight='balanced'
    ),
}

clf_results = []
cm_details = {}
cms_for_plot = {}

for name, model in clf_specs.items():
    f1_folds, prec_folds, rec_folds, acc_folds, auc_folds = [], [], [], [], []
    t0 = time.perf_counter()
    for tr_idx, va_idx in skf.split(X_tr_c, y_tr_c):
        X_f_tr, X_f_va = X_tr_c.iloc[tr_idx], X_tr_c.iloc[va_idx]
        y_f_tr, y_f_va = y_tr_c.iloc[tr_idx], y_tr_c.iloc[va_idx]
        pipe = Pipeline([('pre', make_preprocessor()), ('model', model)])
        pipe.fit(X_f_tr, y_f_tr)
        yp = pipe.predict(X_f_va)
        yprob = pipe.predict_proba(X_f_va)[:, 1]
        f1_folds.append(f1_score(y_f_va, yp, pos_label=1, zero_division=0))
        prec_folds.append(precision_score(y_f_va, yp, pos_label=1, zero_division=0))
        rec_folds.append(recall_score(y_f_va, yp, pos_label=1, zero_division=0))
        acc_folds.append(accuracy_score(y_f_va, yp))
        auc_folds.append(roc_auc_score(y_f_va, yprob))
    t_cv = time.perf_counter() - t0

    # Đánh giá trên tập kiểm tra độc lập (600 hàng)
    final_pipe = Pipeline([('pre', make_preprocessor()), ('model', model)])
    t1 = time.perf_counter()
    final_pipe.fit(X_tr_c, y_tr_c)
    t_fit = time.perf_counter() - t1
    y_pred_test = final_pipe.predict(X_te_c)
    y_prob_test = final_pipe.predict_proba(X_te_c)[:, 1]

    cm = confusion_matrix(y_te_c, y_pred_test)
    tn, fp, fn, tp = [int(x) for x in cm.ravel()]
    cms_for_plot[name] = cm

    test_prec = float(precision_score(y_te_c, y_pred_test, pos_label=1, zero_division=0))
    test_rec = float(recall_score(y_te_c, y_pred_test, pos_label=1, zero_division=0))
    test_f1 = float(f1_score(y_te_c, y_pred_test, pos_label=1, zero_division=0))
    test_acc = float(accuracy_score(y_te_c, y_pred_test))
    test_auc = float(roc_auc_score(y_te_c, y_prob_test))

    clf_results.append({
        'model': name,
        'cv_f1_mean': float(np.mean(f1_folds)),
        'cv_f1_std': float(np.std(f1_folds)),
        'cv_prec_mean': float(np.mean(prec_folds)),
        'cv_rec_mean': float(np.mean(rec_folds)),
        'cv_acc_mean': float(np.mean(acc_folds)),
        'cv_auc_mean': float(np.mean(auc_folds)),
        'cv_time': float(t_cv),
        'train_time': float(t_fit),
    })
    cm_details[name] = {
        'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp,
        'precision': test_prec, 'recall': test_rec, 'f1': test_f1,
        'accuracy': test_acc, 'roc_auc': test_auc,
    }
    print(f'\n[{name}] Test CM: TN={tn}, FP={fp}, FN={fn}, TP={tp} | Test F1={test_f1:.4f}, Acc={test_acc:.4f}, AUC={test_auc:.4f}')

print('\n--- BẢNG KẾT QUẢ PHÂN LỚP (CV 5-FOLD TRÊN TẬP HUẤN LUYỆN) ---')
print(pd.DataFrame(clf_results).to_string(index=False))

# Hình 4: Ma trận nhầm lẫn cho cả 3 mô hình phân lớp trên tập kiểm tra
fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.1))
for i, (ax, (name, cm)) in enumerate(zip(axes, cms_for_plot.items())):
    det = cm_details[name]
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues', cbar=False,
        xticklabels=['No', 'Yes'],
        yticklabels=['No', 'Yes'] if i == 0 else False,
        annot_kws={'size': 13, 'fontweight': 'bold'},
        linewidths=1.2, linecolor='white',
        ax=ax
    )
    ax.set_title(f"{name}\nF1(Yes) = {det['f1']:.3f} | Acc = {det['accuracy']:.3f}", fontsize=10.5, fontweight='bold', pad=10)
    ax.set_xlabel('Nhãn dự đoán', fontsize=9.8)
    ax.set_ylabel('Nhãn thực tế' if i == 0 else '', fontsize=9.8)
    ax.tick_params(axis='both', labelsize=9.8)
    ax.tick_params(axis='y', rotation=0)
plt.subplots_adjust(wspace=0.14)
plt.tight_layout(pad=1.5)
plt.savefig(os.path.join(OUTPUT_DIR, 'hinh4_confusion_matrices.png'), dpi=300, bbox_inches='tight')
plt.close()

# ==============================================================================
# PHẦN D. ĐƯỜNG CONG KIỂM CHỨNG & BẢNG TỔNG HỢP CUỐI CÙNG (TIÊU CHÍ C3)
# ==============================================================================
print('\n' + '=' * 70)
print('PHẦN D. ĐƯỜNG CONG KIỂM CHỨNG & BẢNG TỔNG HỢP')
print('=' * 70)

vc_rows = []
for d, tm, ts, vm, vs in zip(param_range, vc_train_mean, vc_train_std, vc_val_mean, vc_val_std):
    vc_rows.append({
        'max_depth': int(d),
        'train_mean': round(float(tm), 4),
        'train_std': round(float(ts), 4),
        'cv_mean': round(float(vm), 4),
        'cv_std': round(float(vs), 4),
        'gap': round(float(tm - vm), 4),
    })
print('\n--- SỐ LIỆU VALIDATION CURVE (Random Forest - max_depth) ---')
print(pd.DataFrame(vc_rows).to_string(index=False))

# Hình 5: Validation Curve có vùng dưới khớp, quá khớp, ±1 std
fig, ax = plt.subplots(figsize=(9.2, 5.4))
ax.axvspan(0.5, 3.5, alpha=0.12, color='#10B981', label='Vùng đơn giản / dưới khớp (1–3)')
ax.axvspan(5.0, 20.5, alpha=0.10, color='#EF4444', label='Vùng quá khớp (≥ 6)')
ax.plot(param_range, vc_train_mean, 'o-', color='#2563EB', linewidth=2.0, markersize=6, label='Điểm huấn luyện (Train F1)')
ax.fill_between(param_range, vc_train_mean - vc_train_std, vc_train_mean + vc_train_std, alpha=0.12, color='#2563EB')
ax.plot(param_range, vc_val_mean, 's-', color='#F59E0B', linewidth=2.0, markersize=6, label='Điểm kiểm định chéo (CV F1)')
ax.fill_between(param_range, vc_val_mean - vc_val_std, vc_val_mean + vc_val_std, alpha=0.16, color='#F59E0B')
ax.axvline(best_depth, linestyle='--', color='#374151', linewidth=1.6,
           label=f'Giá trị chọn: max_depth = {best_depth} (CV = {vc_val_mean[best_idx]:.4f})')

# Ghi chú giá trị ở điểm đỉnh và điểm quá khớp rõ nhất
ax.annotate(f'Tối ưu: {vc_val_mean[best_idx]:.4f}',
            xy=(best_depth, vc_val_mean[best_idx]),
            xytext=(best_depth + 1.5, vc_val_mean[best_idx] - 0.055),
            arrowprops=dict(arrowstyle='->', color='#374151', lw=1.0),
            fontsize=8.8, fontweight='bold', color='#111827')
ax.annotate('',
            xy=(19.8, vc_train_mean[-1]),
            xytext=(19.8, vc_val_mean[-1]),
            arrowprops=dict(arrowstyle='<->', color='#B91C1C', lw=1.6))
ax.text(19.55, (vc_train_mean[-1] + vc_val_mean[-1]) / 2,
        f'Gap = {vc_train_mean[-1]-vc_val_mean[-1]:.3f}',
        ha='right', va='center', fontsize=9.0, fontweight='bold', color='#991B1B',
        bbox=dict(boxstyle='round,pad=0.25', facecolor='white', edgecolor='#FCA5A5', alpha=0.9))

ax.set_title('Đường cong kiểm chứng: Ảnh hưởng của max_depth (Random Forest)', fontsize=12, fontweight='bold', pad=10)
ax.set_xlabel('Độ sâu tối đa của cây (max_depth)', fontsize=10.5, fontweight='bold')
ax.set_ylabel('F1-score lớp vắng mặt (Yes)', fontsize=10.5, fontweight='bold')
ax.set_xticks(param_range)
ax.set_xlim(0.5, 20.5)
ax.set_ylim(0.30, 0.80)
ax.legend(loc='upper left', fontsize=8.5, frameon=True)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'hinh5_validation_curve_rf.png'), dpi=300, bbox_inches='tight')
plt.close()

# Bảng tổng hợp tất cả mô hình
summary_rows = []
for r in reg_results:
    summary_rows.append({
        'model': r['model'],
        'type': 'Hồi quy',
        'metric': 'R²',
        'score_main': round(r['r2'], 4),
        'cv_std': round(r['cv_r2_std'], 4),
        'train_time': round(r['train_time'], 4),
    })
for c in clf_results:
    summary_rows.append({
        'model': c['model'],
        'type': 'Phân lớp',
        'metric': 'F1 (Yes)',
        'score_main': round(c['cv_f1_mean'], 4),
        'cv_std': round(c['cv_f1_std'], 4),
        'train_time': round(c['train_time'], 4),
    })

print('\n--- BẢNG TỔNG HỢP TẤT CẢ CÁC MÔ HÌNH ---')
print(pd.DataFrame(summary_rows).to_string(index=False))

# Lưu toàn bộ kết quả ra JSON để đồng bộ 100% với báo cáo Word/PDF
results_payload = {
    'random_state': RANDOM_STATE,
    'n_rows_raw': n_rows_raw,
    'n_cols_raw': n_cols_raw,
    'duplicates_count': duplicates_count,
    'n_rows_after_dedup': n_rows_after_dedup,
    'n_rows_final': n_rows_final,
    'missing_after_dedup': missing_after_dedup,
    'weird_schol_val': weird_schol_val,
    'handcap_counts': handcap_counts,
    'wd_min': wd_min,
    'wd_max': wd_max,
    'wd_same_day': wd_same_day,
    'audit_rows': audit_rows,
    'outlier_rows': outlier_rows,
    'strong_corr_rows': strong_corr_rows,
    'eda_stats': {
        'age_mean': round(float(df_clean['Age'].mean()), 2),
        'age_median': round(float(df_clean['Age'].median()), 1),
        'age_no_med': round(age_no_med, 1),
        'age_yes_med': round(age_yes_med, 1),
        'nhan_no': int(nhan_counts['No']),
        'nhan_yes': int(nhan_counts['Yes']),
        'nhan_no_pct': round(float(nhan_counts['No'] / len(df_clean) * 100), 2),
        'nhan_yes_pct': round(float(nhan_counts['Yes'] / len(df_clean) * 100), 2),
        'sms0_yes_pct': round(sms0_yes_pct, 2),
        'sms1_yes_pct': round(sms1_yes_pct, 2),
        'baseline_all_yes_f1': round(baseline_all_yes_f1, 4),
    },
    'reg_results': reg_results,
    'reg_coefs': reg_coefs,
    'residual_check': {
        'n_miss_sd_test': n_miss_sd_test,
        'miss_mae': round(miss_mae, 2),
        'miss_rmse': round(miss_rmse, 2),
        'miss_max': round(miss_max, 2),
        'pres_mae': round(pres_mae, 2),
        'pres_rmse': round(pres_rmse, 2),
        'pres_max': round(pres_max, 2),
    },
    'clf_results': clf_results,
    'cm_details': cm_details,
    'best_depth': best_depth,
    'vc_rows': vc_rows,
    'summary_rows': summary_rows,
}

with open('results_2045240013.json', 'w', encoding='utf-8') as f:
    json.dump(results_payload, f, ensure_ascii=False, indent=2)

print('\nHoàn tất! Đã lưu các biểu đồ trong thư mục:', OUTPUT_DIR)
