"""
Lớp truy cập MongoDB thay thế MySQL, nhưng giữ nguyên cấu trúc hàm.
"""
import datetime, logging
from typing import List, Dict
from pymongo import MongoClient, DESCENDING
from .config import MONGO_URI, MONGO_DB

log = logging.getLogger("db")

# Kết nối MongoDB
client = MongoClient(MONGO_URI)
db = client[MONGO_DB]
plates_collection = db["plates"]

def _conn():
    """Giữ nguyên tên (không dùng thật) để code cũ không lỗi"""
    return plates_collection

def init_schema() -> None:
    """MongoDB không cần schema nhưng tạo index để truy vấn nhanh"""
    try:
        plates_collection.create_index([("ts", DESCENDING)])
        plates_collection.create_index([("plate", 1)])  # Index cho plate
        plates_collection.create_index([("vehicle_type", 1)])  # Index cho vehicle_type
        log.info("MongoDB connected, indexes created successfully.")
    except Exception as e:
        log.error(f"Failed to create MongoDB indexes: {e}")
        
def get_recent_plates(limit: int = 100) -> List[Dict]:
    """Lấy danh sách biển số mới nhất"""
    try:
        cursor = plates_collection.find().sort("ts", DESCENDING).limit(limit)
        rows = []
        for doc in cursor:
            rows.append({
                "plate": doc.get("plate", ""),
                "ts": doc.get("ts"),
                "img_path": doc.get("img_path", ""),
                "vehicle_type": doc.get("vehicle_type", "unknown")
            })
        return rows
    except Exception as e:
        log.error(f"Failed to get recent plates: {e}")
        return []

def save_plate(plate: str, img_path: str, ts: datetime.datetime, vehicle_type: str = "unknown") -> None:
    """Lưu thông tin biển số vào DB với TensorRT structure"""
    try:
        # Validate input
        if not plate or plate == "unknown":
            log.warning(f"Invalid plate: {plate}")
            return
            
        if not img_path:
            log.warning(f"Invalid image path for plate: {plate}")
            return
            
        # Tạo document
        doc = {
            "plate": plate,
            "ts": ts,
            "img_path": img_path,
            "vehicle_type": vehicle_type,
            "created_at": datetime.datetime.now(),
            "source": "tensorrt"  # Đánh dấu nguồn từ TensorRT
        }
        
        # Insert vào MongoDB
        result = plates_collection.insert_one(doc)
        
        if result.inserted_id:
            log.info(f"Saved plate {plate} ({vehicle_type}) -> {img_path}")
        else:
            log.error(f"Failed to save plate {plate}")
            
    except Exception as e:
        log.error(f"Failed to save plate {plate}: {e}")
