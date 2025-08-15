import threading
preview_lock = threading.Lock()
preview_frame = None

def update_preview_frame(frame):
    global preview_frame
    with preview_lock:
        preview_frame = frame.copy()

def get_preview():
    with preview_lock:
        return None if preview_frame is None else preview_frame.copy()