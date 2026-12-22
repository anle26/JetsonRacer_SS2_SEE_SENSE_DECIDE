# JetRacer FA2026 — Smart City (SEE – SENSE – DECIDE)

Repository **1 Git duy nhất** phục vụ trọn vẹn Vòng Chung kết Smart City (**Bài 1 SEE + Bài 2 SENSE + Bài 3 DECIDE**), thiết kế sẵn để kéo trực tiếp lên **NVIDIA Jetson Nano** (JetPack 4.5.1 / Python 3.6 / TensorRT 7.1.3 / ROS Melodic) và niêm phong 1 lần cho cả ngày thi (Mục 8.11c).

## 1. Giao diện thi đấu hợp nhất 2 Tab ([smart_city.ipynb](smart_city.ipynb))

Chỉ cần mở **1 Notebook duy nhất** (`smart_city.ipynb`) trên JupyterLab và chuyển Tab ngay khi thi:

- **Tab 1 — `Bài 1: SEE (Camera + Biển báo)`:**
  - Model 1 (~9 ms): `models/lane_road_only_fast.onnx` / `.engine` (bám mặt đường BEV).
  - Model 2 (~6–10 Hz nền): `models/yolov5nu_see_416.onnx` (10 lớp biển báo & đèn, `opset=11`, `ir=6`) + `DirectionalArrowVerifier`.
  - Đủ 14 slider tinh chỉnh trong 5 phút thi + nút `DONG CAMERA` gọn sạch khi chuyển sang Bài 2.
- **Tab 2 — `Bài 2: SENSE (Thuần LiDAR 2D)`:**
  - **Radar LiDAR 2D trực tiếp** trong JupyterLab (không cần Ubuntu VM / RViz), dùng phép `min-pool` bảo toàn vật mảnh (4 chân khung sắt 2 cm).
  - **Sub-tab `Chạy thi (Tự hành)`:** Bộ lái thuần LiDAR `Disparity-FTG + Reverse Recovery + Loop Tracker` (< 0.5 ms CPU, sẵn slot nạp model `models/sense_lidar_*.onnx` ở Bước 3) + 8 slider chỉnh nhanh trong 5 phút thi + tự ghi log CSV & `rosbag` nộp BTC (Mục 8.6e).
  - **Sub-tab `Thu Data & Map SLAM`:** Lái tay cầm Gamepad (cần trái = ga, cần phải = lái), đánh tag sự kiện live (`clean / recovery / obstacle / dead_end / corner_90`), ghi `scans.npz + telemetry.csv + session.bag` và bấm 1 nút lưu map SLAM `.pgm/.yaml`.
- **An toàn chuyển Tab:** Chuyển Tab tự động `DISARM` (cắt ga = 0) tab cũ + luôn có nút đỏ **`DUNG KHAN CAP TOAN XE`** trên cùng.

## 2. Cấu trúc thư mục

```text
Cheemsity_JetsonRacer_SS2_SC/
├── smart_city.ipynb              # Notebook 2-Tab (Tab 1: Bai 1 SEE | Tab 2: Bai 2 SENSE)
├── configs/
│   ├── hardware.yaml             # CSI camera IMX219 & Waveshare PCA9685 0x40
│   ├── shading.yaml              # Hiệu chuẩn shading cho Model 1 Lane
│   ├── preprocess_see.json       # Khử hồng + khử méo fisheye 160° cho Model 2 SEE
│   ├── smart_city_see.yaml       # Tham số Bài 1 – SEE
│   ├── sense_config.json         # Tham số Bài 2 – SENSE (thuần LiDAR)
│   └── decide_config.json        # Tham số Bài 3 – DECIDE
├── models/                       # Các file ONNX nhẹ (.engine build cục bộ trên xe, không push Git)
├── src/smart_city/               # Mã nguồn 100% tương thích Python 3.6
│   ├── lidar_io.py               # Đọc LiDAR (UDP/ROS/Serial/Synthetic), min-pool, radar, ghi session
│   ├── sense.py                  # LidarGapNavigator (Disparity-FTG + Reverse Recovery + Loop Tracker)
│   ├── sense_ui.py               # Giao diện Tab 2 (Bài 2 – SENSE)
│   └── ui.py                     # Giao diện 2-Tab Hub (`SmartCityHubUI`) + Tab 1 (`SmartCityUI`)
├── scripts/
│   ├── start_lidar_bridge.sh     # Bật cầu nối ROS Melodic (/scan, /odom, /cmd_vel) <-> UDP Py3.6
│   └── save_slam_map.sh          # Lưu map SLAM .pgm/.yaml vào `data/sense_maps/`
├── tools/
│   ├── ros_lidar_bridge.py       # Bridge chạy trên Python 2.7 (ROS Melodic) / 3.6
│   ├── check_lidar_calib.py      # Tìm `angle_offset_deg` (hỗ trợ `--diff-calibrate` trong hẻm hẹp)
│   ├── collect_lidar_data.py     # Thu data LiDAR CLI + rosbag
│   ├── inspect_lidar_dataset.py  # Kiểm tra chất lượng dataset LiDAR & xuất `preview.png`
│   ├── setup_jetson_models.py    # Build TensorRT FP16 cho Bài 1 SEE
│   ├── run_smart_city.py         # Chạy CLI Bài 1 SEE
│   ├── check_hardware.py         # Kiểm tra phần cứng
│   └── check_py36.py             # Kiểm tra cú pháp Python 3.6 trước khi push
└── tests/
    ├── test_smart_city.py        # Kiểm thử Bài 1 SEE + FSM
    └── test_sense_lidar.py       # Kiểm thử Bài 2 SENSE + Giao diện 2 Tab
```

## 3. Quy trình kéo code & vận hành trên Jetson Nano

### Bước 1 — Clone / Pull về Jetson Nano (`~/Cheemsity_JetsonRacer_SS2_SC`)
```bash
git clone https://github.com/anle26/JetsonRacer_SS2_SEE_SENSE_DECIDE.git ~/Cheemsity_JetsonRacer_SS2_SC
cd ~/Cheemsity_JetsonRacer_SS2_SC
sudo nvpmodel -m 1 && nvpmodel -q
```

### Bước 2 — Chạy Bài 1 (Tab 1: SEE)
- Đảm bảo **không** chạy `/gscam` hay `/jetracer` (nếu vừa chạy `slam.launch` thì nhấn `Ctrl+C` tắt trước).
- Build TensorRT FP16 lần đầu: `python3 tools/setup_jetson_models.py --model all`
- Mở `smart_city.ipynb` → giữ **Tab 1** → bấm `1. MO CAMERA` → `2. CHAY SMART CITY`.

### Bước 3 — Chạy / Thu data Bài 2 (Tab 2: SENSE thuần LiDAR)
- Đóng camera ở Tab 1 (nếu đang mở) rồi mở 2 Terminal trên JupyterLab:
  ```bash
  # Terminal 1:
  cd ~/catkin_ws && source /opt/ros/melodic/setup.bash && source devel/setup.bash
  roslaunch jetracer slam.launch

  # Terminal 2:
  cd ~/Cheemsity_JetsonRacer_SS2_SC
  bash scripts/start_lidar_bridge.sh --kill-gscam
  ```
- Hiệu chuẩn hướng mũi xe lần đầu trên mỗi xe (lưu cục bộ vào `configs/sense_tuned.json` không bị ghi đè khi `git pull`):
  ```bash
  python3 tools/check_lidar_calib.py --source udp --diff-calibrate --known-dist 0.50 --thin-test --vehicle-id jetracer_01 --save-config
  ```
- Mở `smart_city.ipynb` → bấm sang **Tab 2 (`Bài 2: SENSE`)** → bấm **`1. MO LIDAR`** → chọn **`2. CHAY SENSE (TU HANH)`** để chạy thi hoặc sang sub-tab **`Thu Data & Map SLAM`** để lái tay cầm thu dữ liệu & lưu map!

## 4. Kiểm tra trên Laptop trước khi `git push`
```powershell
python tools/check_py36.py
python tests/test_smart_city.py
python tests/test_sense_lidar.py
```
