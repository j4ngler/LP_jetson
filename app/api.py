from fastapi import FastAPI, Response
from fastapi.responses import StreamingResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
import threading, cv2, time, numpy as np

import app.preview as preview
from .scheduler import run
from .db import get_recent_plates
from .config import IMG_DIR

# TurboJPEG (nếu có) để encode nhanh
try:
    from turbojpeg import TurboJPEG
    _jpeg = TurboJPEG()
except Exception:
    _jpeg = None

app = FastAPI(title="LP Backend API")

# Static
app.mount("/static", StaticFiles(directory="static"), name="static")
app.mount("/data", StaticFiles(directory=IMG_DIR), name="data")

# Start backend
@app.on_event("startup")
def startup_event():
    threading.Thread(target=run, daemon=True).start()

@app.get("/", response_class=HTMLResponse)
async def index():
    with open("static/index.html", "r", encoding="utf-8") as f:
        return HTMLResponse(f.read())

@app.get("/api/plates")
async def api_plates(limit: int = 50):
    rows = get_recent_plates(limit)
    for r in rows:
        ts_val = r.get("ts")
        if hasattr(ts_val, "isoformat"):
            r["ts"] = ts_val.isoformat()
        else:
            r["ts"] = str(ts_val)
        r["img_url"] = r.get("img_path","").replace(IMG_DIR, "/data")
    return rows

BOUNDARY = b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"

def mjpeg_generator():
    target = (480, 270)   # giảm thêm độ trễ
    quality = 60
    while True:
        img = preview.get_preview()
        if img is None:
            time.sleep(0.01); continue
        if img.shape[:2] != (target[1], target[0]):
            img = cv2.resize(img, target, interpolation=cv2.INTER_AREA)
        img = np.ascontiguousarray(img)
        if _jpeg is not None:
            jpg = _jpeg.encode(img, quality=quality, subsample=2)
        else:
            ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
            if not ok: continue
            jpg = buf.tobytes()
        yield BOUNDARY + jpg + b"\r\n"
        # không sleep để luôn phát khung mới nhất; nếu CPU cao, đặt time.sleep(0.001)

@app.get("/view", response_class=HTMLResponse)
def view():
    return HTMLResponse("<h2>Live</h2><img src='/stream' width='640'/>")

@app.get("/stream")
def stream():
    return StreamingResponse(
        mjpeg_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0, no-transform",
            "Pragma": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )

# (tuỳ chọn) endpoint debug nhanh
@app.get("/debug/preview")
def debug_preview():
    return preview.stats()

@app.get("/snap")
def snap():
    img = preview.get_preview()
    if img is None:
        return Response("no frame", media_type="text/plain", status_code=503)
    ok, jpg = cv2.imencode(".jpg", img)
    return Response(jpg.tobytes(), media_type="image/jpeg")