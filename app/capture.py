import cv2, time, logging, queue
from .config import RTSP_URL, USE_WEBCAM, WEBCAM_ID
import app.preview as preview

log = logging.getLogger("capture")

def capture_worker(stop_event, frame_queue):
    cap = None

    def connect():
        nonlocal cap
        if cap: cap.release()

        if USE_WEBCAM:
            cap = cv2.VideoCapture(WEBCAM_ID, cv2.CAP_V4L2)
            if not cap or not cap.isOpened():
                log.error(f"[CAPTURE] Cannot open V4L2 dev {WEBCAM_ID}; retry...")
                return False
            try:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                cap.set(cv2.CAP_PROP_FPS, 30)
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass
            t0 = time.time()
            ok = False
            while time.time() - t0 < 0.5:
                ret, _ = cap.read()
                if ret:
                    ok = True
                    break
                time.sleep(0.02)
            if not ok:
                try:
                    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"YUYV"))
                except Exception:
                    pass
            log.info(f"[CAPTURE] V4L2 webcam opened: {WEBCAM_ID}")
            return True
        else:
            cap = cv2.VideoCapture(RTSP_URL)
            if not cap or not cap.isOpened():
                log.error(f"[CAPTURE] Cannot open RTSP {RTSP_URL}; retry...")
                return False
            try:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass
            log.info("[CAPTURE] RTSP opened.")
            return True

    while not stop_event.is_set() and not connect():
        time.sleep(1.5)
    if stop_event.is_set():
        return

    last_ok = time.time()
    err_cnt = 0
    while not stop_event.is_set():
        ret, frame = cap.read()
        if not ret or frame is None:
            err_cnt += 1
            if err_cnt >= 5 or time.time() - last_ok > 2:
                if not connect():
                    time.sleep(0.5)
                err_cnt = 0
                last_ok = time.time()
            time.sleep(0.01)
            continue

        err_cnt = 0
        last_ok = time.time()

        # cập nhật preview trước
        preview.update_preview_frame(frame)

        # flush toàn bộ khung cũ để luôn giữ khung mới nhất
        while not frame_queue.empty():
            try:
                frame_queue.get_nowait()
            except queue.Empty:
                break
        try:
            frame_queue.put_nowait(frame)
        except queue.Full:
            pass

        # rất nhỏ để nhường CPU
        time.sleep(0.002)

    if cap: cap.release()
    log.info("[CAPTURE] Stopped.")