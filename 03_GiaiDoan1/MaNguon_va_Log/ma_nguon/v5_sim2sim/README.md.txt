# Mã nguồn V5 - Thực nghiệm Sim2sim
**Thành viên:** Nguyễn Trần Thiên Nhân
**Nhiệm vụ:** Bước V5 - Thực nghiệm chuyển giao Sim2sim

## Cấu trúc thư mục
- `01_script_chinh/`: File sim2sim.py đã sửa để quét tham số khối lượng
- `02_isaacgym_gia/`: Thư mục isaacgym giả (tránh lỗi Segmentation fault)
- `03_script_phu_tro/`: Script vẽ biểu đồ kết quả
- `05_requirements.txt`: Danh sách thư viện cần cài

## Hướng dẫn chạy
1. Cài đặt môi trường: `conda activate myenv`
2. Cấu hình biến môi trường (4 dòng export)
3. Chạy: `python humanoid/scripts/sim2sim.py --load_model logs/XBot_ppo/exported/policies/policy_example.pt`
4. Đổi mức khối lượng: sửa `MASS_SCALE` trong sim2sim.py (0.8, 1.2)