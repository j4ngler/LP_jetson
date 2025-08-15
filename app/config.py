import os

# ==== CAMERA CONFIG ====
USE_WEBCAM = os.getenv("USE_WEBCAM", "true").lower() == "true"
WEBCAM_ID    = int(os.getenv("WEBCAM_ID", "0"))

# Jetson/GStreamer
USE_GSTREAMER = os.getenv("USE_GSTREAMER", "true").lower() == "true"
# usb | csi | rtsp
CAMERA_TYPE   = os.getenv("CAMERA_TYPE", "usb")
V4L2_DEVICE   = os.getenv("V4L2_DEVICE", "/dev/video0")
CSI_SENSOR_ID = int(os.getenv("CSI_SENSOR_ID", "0"))

# Camera & xử lý
RTSP_URL = os.getenv("RTSP_URL", "") #"rtsp://admin:UIZCHI@192.168.100.98:554/cam/realmonitor?channel=1&subtype=0"
DETECT_EVERY_SEC  = int(os.getenv("DETECT_EVERY_SEC", "5"))

# Lưu ảnh
IMG_DIR           = os.getenv("IMG_DIR", "data")
KEEP_DAYS         = int(os.getenv("KEEP_DAYS", "15"))

# MQTT
MQTT_HOST  = os.getenv("MQTT_HOST", "123.30.140.221")
MQTT_PORT  = int(os.getenv("MQTT_PORT", "1883"))
MQTT_USER  = os.getenv("MQTT_USER", "iotuser")
MQTT_PASS  = os.getenv("MQTT_PASS", "ecomes")
MQTT_TOPIC = os.getenv("MQTT_TOPIC", "ai/license_plate")

# MongoDB Configuration
MONGO_HOST = os.getenv("MONGO_HOST", "localhost")
MONGO_PORT = int(os.getenv("MONGO_PORT", "27017"))
MONGO_USER = os.getenv("MONGO_USER", "admin")
MONGO_PASS = os.getenv("MONGO_PASS", "admin123")
MONGO_DB = os.getenv("MONGO_DB", "license_plate")
MONGO_AUTH_SOURCE = os.getenv("MONGO_AUTH_SOURCE", "admin")

# MongoDB URI không cần authentication
MONGO_URI = os.getenv("MONGO_URI", f"mongodb://{MONGO_HOST}:{MONGO_PORT}/{MONGO_DB}")

