# NHẬT KÝ CÀI ĐẶT VÀ ĐÁNH GIÁ MÔ HÌNH

**Người thực hiện:** Phạm Quốc Ân (Thành viên 02)  
**Đề tài:** HR-07 – Humanoid-Gym: Huấn luyện chính sách vận động cho Robot hình người với chuyển giao Sim-to-Real Zero-Shot  

---

## 1. Cấu hình máy kiểm thử
* **Thiết bị:** Laptop MSI Modern 14
* **CPU:** 13th Gen Intel(R) Core(TM) i7-1355U (1.70 GHz)
* **RAM:** 16.0 GB (15.7 GB usable)
* **GPU / Đồ họa:** Intel(R) Iris(R) Xe Graphics (128 MB)
* **Hệ điều hành:** Windows 11 (cài đặt thêm Ubuntu 22.04 LTS qua WSL2 để chạy mô phỏng)

---

## 2. Môi trường và thư viện cài đặt
* **Trình quản lý môi trường:** Miniconda (tạo môi trường ảo tên `myenv`)
* **Phiên bản Python:** 3.8 (`3.8.20`)
* **PyTorch:** `1.13.1+cu117` (CUDA `11.7`)
* **NumPy:** `1.23.5`
* **MuJoCo:** `2.3.6` (`mujoco-python-viewer==0.1.4`)
* **Mã commit repo `humanoid-gym`:** `ae46e20`

---

## 3. Quy trình cài đặt môi trường Humanoid-Gym

### a) Chuẩn bị môi trường Linux trên Windows (WSL2)
1. Mở Windows PowerShell với quyền **Run as administrator**.
2. Chạy lệnh:
   ```powershell
   wsl --install
   ```
3. Khởi động lại máy tính, mở Ubuntu và thiết lập tên người dùng (viết liền không dấu) cùng mật khẩu.

### b) Cài đặt Miniconda và tạo môi trường ảo
```bash
mkdir -p ~/miniconda3
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O ~/miniconda3/miniconda.sh
bash ~/miniconda3/miniconda.sh -b -u -p ~/miniconda3
rm -rf ~/miniconda3/miniconda.sh

~/miniconda3/bin/conda init bash
# Đóng và mở lại cửa sổ Ubuntu, sau đó chạy:
conda create -n myenv python=3.8 -y
conda activate myenv
```

### c) Cài đặt PyTorch và công cụ nền tảng
```bash
pip install torch==1.13.1 torchvision==0.14.1 torchaudio==0.13.1 --index-url https://download.pytorch.org/whl/cu117
sudo apt update && sudo apt install build-essential libpython3.8 -y
```

### d) Cài đặt Isaac Gym (Preview 4)
1. Tải tệp `IsaacGym_Preview_4_Package.tar.gz` bản dành cho Linux từ mục **Download From Archive** trên trang NVIDIA.
2. Chép tệp vào thư mục home trong Ubuntu (qua đường dẫn `\\wsl$`).
3. Giải nén và cài đặt:
   ```bash
   tar -xvf IsaacGym_Preview_4_Package.tar.gz
   cd isaacgym/python
   pip install -e .
   ```

### e) Cài đặt Humanoid-Gym và chạy kiểm thử Baseline
```bash
cd ~
git clone https://github.com/roboterax/humanoid-gym.git
cd humanoid-gym
pip install -e .

# Chạy kiểm thử Sim2Sim với checkpoint có sẵn
python humanoid/scripts/sim2sim.py --load_model logs/XBot_ppo/exported/policies/policy_example.pt
```

---

## 4. Các lỗi phát sinh và giải pháp khắc phục

| STT | Lỗi phát sinh | Nguyên nhân | Giải pháp khắc phục |
|:---:|---|---|---|
| 1 | `CondaToSNonInteractiveError` khi tạo môi trường | Chưa đồng ý điều khoản kênh mặc định của Conda | Chạy lệnh `conda tos accept` trước khi chạy `conda create`. |
| 2 | Lỗi `git clone` do ký tự lạ | Sao chép URL từ tài liệu bị dính dấu ngoặc vuông `[...]` | Xóa bỏ ký tự ngoặc vuông, chỉ giữ URL thuần khi clone. |
| 3 | Không thấy link tải Isaac Gym | Trang chủ NVIDIA thông báo ngừng hỗ trợ (Deprecated) | Cuộn xuống mục **Download From Archive** để tải bản Preview 4. |
| 4 | Lỗi toán tử `&&` trên Windows | PowerShell 5.1 không hỗ trợ cú pháp `&&` | Tách thành từng lệnh riêng hoặc chạy trong Ubuntu/Anaconda Prompt. |
| 5 | Lỗi thiếu thư viện `isaacgym` khi cài `humanoid-gym` | Chưa cài đặt package `isaacgym` trước | Vào `isaacgym/python` chạy `pip install -e .` trước rồi mới cài `humanoid-gym`. |
| 6 | Lỗi giải nén `0x80070522` trên Windows | Windows không tạo được symlink/file `.so` đặc thù của Linux | Chọn **Skip** hoặc thực hiện giải nén trực tiếp bên trong Ubuntu WSL2 (`tar -xvf`). |
| 7 | Sập module (`failed to preload PhysX libs`) | Thư viện vật lý Isaac Gym không tương thích Windows | Chuyển sang môi trường Ubuntu Linux qua WSL2 (`wsl --install`). |
| 8 | Cảnh báo thiếu `libcuda.so.1` khi chạy mô phỏng | Máy không có GPU NVIDIA rời (dùng Intel Iris Xe) | Chuyển sang thực thi trên CPU với MuJoCo (`sim2sim.py`) để kiểm chứng Zero-Shot. |

---

## 5. Tài nguyên bàn giao
* **Repo gốc:** `https://github.com/roboterax/humanoid-gym` (commit `ae46e20`)
* **File môi trường:** `requirements.txt` (đã làm sạch đường dẫn cục bộ để sử dụng chung cho nhóm).
