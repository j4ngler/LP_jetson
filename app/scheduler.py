import logging, threading, time, queue
from app.capture import capture_worker
from app.detector import detect_worker, ocr_worker
from app.utils import cleanup_old
from app.config import IMG_DIR, KEEP_DAYS

log = logging.getLogger("scheduler")

# Queue nhỏ để luôn xử lý frame MỚI NHẤT
frame_queue = queue.Queue(maxsize=1)
ocr_queue   = queue.Queue(maxsize=20)

stop_event = threading.Event()

def _cleanup_loop():
    log.info("[Scheduler] Cleanup loop START.")
    while not stop_event.is_set():
        try:
            cleanup_old(IMG_DIR, KEEP_DAYS)
        except Exception as e:
            log.error(f"[CLEANUP] {e}")
        time.sleep(3600)

def _health_monitor():
    while not stop_event.is_set():
        try:
            log.info(f"[HEALTH] q_frame={frame_queue.qsize()}/{frame_queue.maxsize}, "
                     f"q_ocr={ocr_queue.qsize()}/{ocr_queue.maxsize}")
        except Exception:
            pass
        time.sleep(5)

def run():
    threads = [
        threading.Thread(target=capture_worker, args=(stop_event, frame_queue), daemon=True, name="Capture"),
        threading.Thread(target=detect_worker,  args=(stop_event, frame_queue, ocr_queue), daemon=True, name="Detect"),
        threading.Thread(target=ocr_worker,     args=(stop_event, ocr_queue), daemon=True, name="OCR"),
        threading.Thread(target=_cleanup_loop,  daemon=True, name="Cleanup"),
        threading.Thread(target=_health_monitor,daemon=True, name="Health"),
    ]
    for t in threads: t.start()

    log.info("Scheduler STARTED.")
    try:
        while not stop_event.is_set():
            time.sleep(1)
    except KeyboardInterrupt:
        stop()
    finally:
        for t in threads: t.join(timeout=2)
        log.info("Scheduler STOPPED.")

def stop():
    stop_event.set()
    try:
        frame_queue.put_nowait(None)
    except queue.Full:
        pass