# JetRacer FA2026 — Smart City (SEE – SENSE – DECIDE)

Repository gọn sạch **chỉ dành riêng cho Vòng Chung kết Smart City** (không chứa code/model dư thừa của Vòng 2 Speed Track), thiết kế sẵn để kéo trực tiếp lên **NVIDIA Jetson Nano** (JetPack 4.5.1 / Python 3.6 / TensorRT 7.1.3) không cần cài thêm thư viện (`zero-install`, tự dùng `libcuda.so` ctypes).

## 1. Kiến trúc hệ thống trên Jetson Nano

- **Model 1 (30 Hz — Bám mặt đường BEV):** `models/lane_road_only_fast.onnx` / `.engine` (~9 ms/frame trên Jetson Nano).
- **Model 2 (10 Hz luồng nền — Nhận diện 10 lớp SEE):** `models/yolov5nu_see_416.onnx` (mặc định) và `models/yolov8n_see_416.onnx` (dự phòng), đã xuất chuẩn **`opset=11`, `ir_version=6`** cho TensorRT 7.1.3.
- **Tiền xử lý 2 nhánh tách biệt:**
  - Nhánh Lane: `configs/shading.yaml` (khớp miền huấn luyện bám đường).
  - Nhánh SEE: `configs/preprocess_see.json` (khử hồng IMX219 + khử méo ống kính fisheye 160°).
- **SENSE & DECIDE sẵn sàng mở rộng:** `src/smart_city/sense.py` (LiDAR phanh/né vật cản + hành lang thiếu sáng) và `src/smart_city/decide.py` (phát hiện xung đột biển báo ↔ vật cản + khung đỗ xe Ackermann).
- **Nhật ký vận hành (Mục 8.6e):** Tự động ghi `logs/smartcity_*.csv` mỗi lượt chạy.

## 2. Cấu trúc thư mục

```text
Cheemsity_JetsonRacer_SS2_SC/
├── smart_city.ipynb            # Notebook chạy trực tiếp trên JupyterLab của Jetson Nano
├── configs/
│   ├── hardware.yaml           # Cấu hình CSI camera IMX219 & Waveshare PCA9685 0x40
│   ├── shading.yaml            # Hiệu chuẩn shading cho Model 1 Lane
│   ├── preprocess_see.json     # Khử hồng + khử méo fisheye 160° cho Model 2 SEE
│   ├── smart_city_see.yaml     # Tham số vận hành SEE + FSM 10 lớp + cua 90°
│   ├── sense_config.json       # Tham số chuẩn bị cho Bài 2 – SENSE (LiDAR)
│   └── decide_config.json      # Tham số chuẩn bị cho Bài 3 – DECIDE (Xung đột & Đỗ xe)
├── models/
│   ├── lane_road_only_fast.onnx & .engine
│   ├── yolov5nu_see_416.onnx   (opset=11, ir=6)
│   └── yolov8n_see_416.onnx    (opset=11, ir=6)
├── src/smart_city/             # Mã nguồn gọn sạch 100% tương thích Python 3.6
├── tools/
│   ├── setup_jetson_models.py  # Build FP16 TensorRT trên Jetson Nano
│   ├── run_smart_city.py       # Chạy CLI (dryrun / nvidia / video / synthetic)
│   ├── check_hardware.py       # Kiểm tra CSI camera / I2C 0x40 / servo
│   └── check_py36.py           # Kiểm tra cú pháp Python 3.6 trước khi push
└── tests/test_smart_city.py    # Kiểm thử tự động
```

## 3. Quy trình kéo code & test trên sa bàn (Jetson Nano)

### Bước 1 — Clone / Pull về Jetson Nano vào thư mục `~/Cheemsity_JetsonRacer_SS2_SC`
```bash
git clone https://github.com/anle26/JetsonRacer_SS2_SEE_SENSE_DECIDE.git ~/Cheemsity_JetsonRacer_SS2_SC
cd ~/Cheemsity_JetsonRacer_SS2_SC
```

### Bước 2 — Build TensorRT FP16 engine (chỉ mất ~2 phút ở lần đầu trên mỗi xe)
```bash
python3 tools/setup_jetson_models.py --model all
```

### Bước 3 — Test an toàn trước khi hạ bánh
```bash
# Kiểm tra phần cứng camera + I2C (0x40):
python3 tools/check_hardware.py --driver nvidia

# Test camera + 2 model TensorRT KHONG QUAY BANH (đưa biển báo trước xe xem log):
python3 tools/run_smart_city.py --driver dryrun --source csi --max-seconds 60
```

### Bước 4 — Chạy trên sa bàn Smart City
- **Cách 1 — Qua JupyterLab (có video live + slider tinh chỉnh trong 5 phút thi):**
  ```bash
  jupyter lab --ip=0.0.0.0 --no-browser
  ```
  Mở `smart_city.ipynb` → bấm **1. MO CAMERA** → kiểm tra mặt đường xanh + khung biển báo → bấm **2. CHAY SMART CITY**. Chỉnh xong bấm **LUU CONFIG** (`configs/smart_city_tuned.yaml`).
- **Cách 2 — Qua CLI (FPS tối đa, tự ghi log CSV + video):**
  ```bash
  python3 tools/run_smart_city.py --driver nvidia --source csi --override configs/smart_city_tuned.yaml --record
  ```

## 4. Kiểm tra trên Laptop trước khi push
```powershell
python tools/check_py36.py
python tests/test_smart_city.py
```
