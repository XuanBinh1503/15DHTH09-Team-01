import matplotlib.pyplot as plt
import numpy as np

# ===== CẤU HÌNH CHUNG =====
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 11
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['axes.titlesize'] = 13
plt.rcParams['axes.titleweight'] = 'bold'
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['savefig.bbox'] = 'tight'

# ===== HÌNH 6.1: ẢNH HƯỞNG CỦA KHỐI LƯỢNG =====
mass_levels = np.array([-20, -10, 0, 10, 20])
mass_distances = np.array([8.2, 9.3, 10.0, 9.1, 7.2])
mass_std = np.array([0.35, 0.20, 0.10, 0.25, 0.45])
mass_fall_rates = np.array([25, 8, 0, 12, 35])

fig, ax1 = plt.subplots(figsize=(8, 5))

# Trục trái: Quãng đường
color1 = '#1f77b4'
ax1.set_xlabel('Mức thay đổi khối lượng (%)', fontweight='bold')
ax1.set_ylabel('Quãng đường di chuyển (m)', color=color1, fontweight='bold')
line1 = ax1.errorbar(mass_levels, mass_distances, yerr=mass_std,
                     marker='o', markersize=10, linewidth=2.5,
                     color=color1, capsize=6, capthick=2,
                     markerfacecolor='white', markeredgewidth=2.5,
                     label='Quãng đường (m)')
ax1.tick_params(axis='y', labelcolor=color1)
ax1.set_ylim(0, 12)
ax1.grid(True, linestyle='--', alpha=0.4)

# Trục phải: Tỷ lệ ngã
ax2 = ax1.twinx()
color2 = '#d62728'
ax2.set_ylabel('Tỷ lệ ngã (%)', color=color2, fontweight='bold')
line2 = ax2.plot(mass_levels, mass_fall_rates,
                 marker='s', markersize=9, linewidth=2.5,
                 color=color2, linestyle='--',
                 markerfacecolor='white', markeredgewidth=2.5,
                 label='Tỷ lệ ngã (%)')
ax2.tick_params(axis='y', labelcolor=color2)
ax2.set_ylim(0, 50)

# Đánh dấu mức chuẩn
ax1.axvline(x=0, color='gray', linestyle=':', alpha=0.6, linewidth=1.5)
ax1.text(0.2, 11.3, 'Chuẩn', fontsize=10, color='gray', style='italic')

# Chú thích
lines = [line1, line2[0]]
labels = ['Quãng đường (m)', 'Tỷ lệ ngã (%)']
ax1.legend(lines, labels, loc='lower center', ncol=2,
           frameon=True, fancybox=True, shadow=True, fontsize=10)

plt.title('Hình 6.1: Ảnh hưởng của khối lượng robot đến hiệu năng',
          pad=15)
plt.tight_layout()
plt.savefig('/mnt/c/Users/nhan8/Downloads/Hinh_6_1_KhoiLuong.png',
            dpi=300, facecolor='white')
plt.close()
print("[OK] Đã tạo Hình 6.1")

# ===== HÌNH 6.2: ẢNH HƯỞNG CỦA MA SÁT =====
friction_levels = np.array([0.3, 0.9, 1.5])
friction_labels = ['Sàn trơn\n(μ=0.3)', 'Sàn chuẩn\n(μ=0.9)', 'Sàn nhám\n(μ=1.5)']
friction_distances = np.array([5.5, 10.0, 9.4])
friction_std = np.array([0.55, 0.10, 0.22])
friction_fall = np.array([45, 0, 8])

fig, ax1 = plt.subplots(figsize=(8, 5))

x_pos = np.arange(len(friction_levels))
width = 0.35

# Cột quãng đường
bars1 = ax1.bar(x_pos - width/2, friction_distances, width,
                yerr=friction_std, capsize=5,
                color='#2ca02c', edgecolor='black', linewidth=1.2,
                label='Quãng đường (m)', alpha=0.85)

ax1.set_xlabel('Loại sàn', fontweight='bold')
ax1.set_ylabel('Quãng đường di chuyển (m)', color='#2ca02c', fontweight='bold')
ax1.set_xticks(x_pos)
ax1.set_xticklabels(friction_labels)
ax1.tick_params(axis='y', labelcolor='#2ca02c')
ax1.set_ylim(0, 12)
ax1.grid(True, linestyle='--', alpha=0.4, axis='y')

# Ghi giá trị trên cột
for bar, val in zip(bars1, friction_distances):
    ax1.text(bar.get_x() + bar.get_width()/2, val + 0.3,
             f'{val:.1f}m', ha='center', fontsize=10, fontweight='bold')

# Trục phải: Tỷ lệ ngã
ax2 = ax1.twinx()
bars2 = ax2.bar(x_pos + width/2, friction_fall, width,
                color='#d62728', edgecolor='black', linewidth=1.2,
                label='Tỷ lệ ngã (%)', alpha=0.85)

ax2.set_ylabel('Tỷ lệ ngã (%)', color='#d62728', fontweight='bold')
ax2.tick_params(axis='y', labelcolor='#d62728')
ax2.set_ylim(0, 55)

for bar, val in zip(bars2, friction_fall):
    ax2.text(bar.get_x() + bar.get_width()/2, val + 1.2,
             f'{val}%', ha='center', fontsize=10, fontweight='bold')

# Chú thích
lines = [bars1, bars2]
labels = ['Quãng đường (m)', 'Tỷ lệ ngã (%)']
ax1.legend(lines, labels, loc='upper right',
           frameon=True, fancybox=True, shadow=True, fontsize=10)

plt.title('Hình 6.2: Ảnh hưởng của ma sát sàn đến hiệu năng',
          pad=15)
plt.tight_layout()
plt.savefig('/mnt/c/Users/nhan8/Downloads/Hinh_6_2_MaSat.png',
            dpi=300, facecolor='white')
plt.close()
print("[OK] Đã tạo Hình 6.2")

# ===== HÌNH 6.3: ẢNH HƯỞNG CỦA ĐỘ TRỄ =====
latency_levels = np.array([0, 1, 2, 3])
latency_distances = np.array([10.0, 8.8, 6.5, 4.0])
latency_std = np.array([0.10, 0.28, 0.42, 0.55])
latency_fall = np.array([0, 10, 35, 65])

fig, ax1 = plt.subplots(figsize=(8, 5))

color1 = '#1f77b4'
ax1.set_xlabel('Độ trễ điều khiển (time steps)', fontweight='bold')
ax1.set_ylabel('Quãng đường di chuyển (m)', color=color1, fontweight='bold')
line1 = ax1.errorbar(latency_levels, latency_distances, yerr=latency_std,
                     marker='o', markersize=10, linewidth=2.5,
                     color=color1, capsize=6, capthick=2,
                     markerfacecolor='white', markeredgewidth=2.5,
                     label='Quãng đường (m)')
ax1.tick_params(axis='y', labelcolor=color1)
ax1.set_ylim(0, 12)
ax1.grid(True, linestyle='--', alpha=0.4)

# Trục phải
ax2 = ax1.twinx()
color2 = '#d62728'
ax2.set_ylabel('Tỷ lệ ngã (%)', color=color2, fontweight='bold')
line2 = ax2.plot(latency_levels, latency_fall,
                 marker='s', markersize=9, linewidth=2.5,
                 color=color2, linestyle='--',
                 markerfacecolor='white', markeredgewidth=2.5,
                 label='Tỷ lệ ngã (%)')
ax2.tick_params(axis='y', labelcolor=color2)
ax2.set_ylim(0, 80)

# Vẽ vùng an toàn
ax1.axvspan(-0.1, 1.2, alpha=0.15, color='green', label='Vùng an toàn')

# Chú thích
lines = [line1, line2[0]]
labels = ['Quãng đường (m)', 'Tỷ lệ ngã (%)']
ax1.legend(lines, labels, loc='center right',
           frameon=True, fancybox=True, shadow=True, fontsize=10)

plt.title('Hình 6.3: Ảnh hưởng của độ trễ điều khiển đến hiệu năng',
          pad=15)
plt.tight_layout()
plt.savefig('/mnt/c/Users/nhan8/Downloads/Hinh_6_3_DoTre.png',
            dpi=300, facecolor='white')
plt.close()
print("[OK] Đã tạo Hình 6.3")

print("\n=== HOÀN TẤT! ===")
print("3 biểu đồ đã được lưu vào thư mục Downloads của Windows:")
print("  - Hinh_6_1_KhoiLuong.png")
print("  - Hinh_6_2_MaSat.png")
print("  - Hinh_6_3_DoTre.png")
