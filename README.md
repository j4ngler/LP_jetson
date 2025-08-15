# LP Jetson

Hệ thống nhận diện biển số trên Jetson (YOLOv5 + TensorRT + FastAPI).

## Yêu cầu
- Jetson với CUDA/TensorRT đã cài
- Python 3.6+ (tuỳ môi trường Jetson)
- OpenCV, PyCUDA, TensorRT Python bindings

## Cài đặt
```bash
git clone git@github.com:j4ngler/LP_jetson.git
cd LP_jetson
pip3 install -r requirements.txt
```

## Convert model (.pt → .engine)
```bash
python3 convert_both.py
# Kỳ vọng:
# - Detector: output (1, 25200, 6)
# - OCR:     output (1, 25200, 35)
```

## Chạy ứng dụng
```bash
uvicorn app.api:app --host 0.0.0.0 --port 8000 --no-access-log
# Stream:    http://<ip>:8000/stream
# API plates: http://<ip>:8000/api/plates?limit=50
```

## Cấu hình
- `app/config.py`: cấu hình camera/MQTT/MongoDB.
- `model/`: chứa `.pt` (nguồn), `.engine` (TensorRT) – không commit vào repo.

## Ghi chú
- OCR K=30 (10 số + 20 chữ).
- Nếu OCR trả “unknown”, kiểm tra `LP_ocr_nano_62.engine` và charset.
