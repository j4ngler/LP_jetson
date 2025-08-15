# detector.py
import os, cv2, re, time, queue, logging, threading, numpy as np, datetime
import tensorrt as trt
from .trt_infer import infer_trt, infer_ocr
from . import trt_infer
from .utils import ensure_dir, save_image
from .config import IMG_DIR
from .db import save_plate
from .mqtt_client import publish_plate

logger = logging.getLogger("detector")
logger.setLevel(logging.WARNING)
TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

_engine_lock = threading.Lock()
_det_engine = None
_ocr_engine = None

MOTOR_PLATE_PATTERN = re.compile(r'^(?:\d{2}[A-Z]\d\d{5}|\d{2}[A-Z]{2}\d{5}|\d{2}[A-Z]\d\d{4})$')
CAR_PLATE_PATTERN  = re.compile(r'^\d{2}[A-Z]\d{5}$')
def _valid_plate(s: str) -> bool:
    s = s.upper().replace(" ", "").replace("-", "").replace(".", "")
    return bool(MOTOR_PLATE_PATTERN.fullmatch(s) or CAR_PLATE_PATTERN.fullmatch(s))

def _load_engine(path: str):
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    with open(path, "rb") as f, trt.Runtime(TRT_LOGGER) as rt:
        return rt.deserialize_cuda_engine(f.read())

def get_engine(path: str, kind: str):
    global _det_engine, _ocr_engine
    with _engine_lock:
        if kind == "det" and _det_engine is None: _det_engine = _load_engine(path)
        if kind == "ocr" and _ocr_engine is None: _ocr_engine = _load_engine(path)
    return _det_engine if kind == "det" else _ocr_engine

def _letterbox(img, new_shape=(640, 640), color=(114,114,114)):
    h0, w0 = img.shape[:2]
    r = min(new_shape[0]/h0, new_shape[1]/w0)
    new_unpad = (int(round(w0*r)), int(round(h0*r)))
    im = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
    dw, dh = new_shape[1]-new_unpad[0], new_shape[0]-new_unpad[1]
    top = int(round(dh/2 - 0.1)); bottom = int(round(dh/2 + 0.1))
    left = int(round(dw/2 - 0.1)); right  = int(round(dw/2 + 0.1))
    padded = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    # Trả cả thông tin để ánh xạ ngược bbox về hệ toạ độ gốc
    return padded, r, left, top

def _letterbox_ocr(img, new_shape=(640, 640), color=(114,114,114)):
    h0, w0 = img.shape[:2]
    r = min(new_shape[0]/h0, new_shape[1]/w0)
    new_unpad = (int(round(w0*r)), int(round(h0*r)))
    # Dùng INTER_AREA cho nhánh OCR để tăng sắc nét
    im = cv2.resize(img, new_unpad, interpolation=cv2.INTER_AREA)
    dw, dh = new_shape[1]-new_unpad[0], new_shape[0]-new_unpad[1]
    top = int(round(dh/2 - 0.1)); bottom = int(round(dh/2 + 0.1))
    left = int(round(dw/2 - 0.1)); right  = int(round(dw/2 + 0.1))
    return cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)

def _expand_and_letterbox(img, xi1, yi1, xi2, yi2, ratio=0.15):
    h, w = img.shape[:2]
    pad = int(ratio * max(xi2 - xi1, yi2 - yi1))
    x1 = max(0, xi1 - pad); y1 = max(0, yi1 - pad)
    x2 = min(w-1, xi2 + pad); y2 = min(h-1, yi2 + pad)
    crop = img[y1:y2, x1:x2]
    if crop.size == 0: return crop
    return _letterbox_ocr(crop, (640, 640))

def _postprocess_yolo(out, conf_thres=0.40, iou_thres=0.45):
    if out is None: return np.zeros((0,6), np.float32)
    arrs = []
    for a in (out if isinstance(out, (list, tuple)) else [out]):
        try:
            a = np.asarray(a, dtype=np.float32).ravel()
            if a.size % 6 == 0 and a.size > 0: arrs.append(a)
        except Exception: pass
    if not arrs: return np.zeros((0,6), np.float32)
    cand = max(arrs, key=lambda x: x.size).reshape(-1,6)
    xc,yc,w,h,conf = cand[:,0],cand[:,1],cand[:,2],cand[:,3],cand[:,4]
    if max(w.max(), h.max()) <= 2.0:
        s = 640.0; xc,yc,w,h = xc*s, yc*s, w*s, h*s
    keep = conf > conf_thres
    if not np.any(keep): return np.zeros((0,6), np.float32)
    xc,yc,w,h,conf = xc[keep],yc[keep],w[keep],h[keep],conf[keep]
    x1 = (xc - w/2).clip(0, 640); y1 = (yc - h/2).clip(0,640)
    x2 = (xc + w/2).clip(0, 640); y2 = (yc + h/2).clip(0,640)
    boxes = np.stack([x1,y1,x2,y2,conf,np.zeros_like(conf)], axis=1).astype(np.float32)
    xywh = np.stack([x1, y1, x2-x1, y2-y1], axis=1).astype(np.int32).tolist()
    scores = conf.astype(float).tolist()
    idxs = cv2.dnn.NMSBoxes(xywh, scores, conf_thres, iou_thres)
    if idxs is None or len(idxs) == 0: return np.zeros((0,6), np.float32)
    idxs = np.array(idxs).reshape(-1)
    return boxes[idxs]

def detect_only(frame, det_engine, det_ctx):
    im, r, pad_left, pad_top = _letterbox(frame, (640,640))
    inp = cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    out = infer_trt(det_engine, det_ctx, inp, input_shape=(1,3,640,640))
    boxes = _postprocess_yolo(out, 0.40, 0.45)
    # Lưu meta để quy đổi bbox về toạ độ gốc
    return (boxes, r, pad_left, pad_top), 0.0

def detect_worker(stop_event, frame_queue, ocr_queue):
    det_engine = get_engine("model/LP_detector_nano_61.engine", "det")
    with trt_infer.cuda_lock:
        trt_infer._ctx_push()
        try:
            det_ctx = det_engine.create_execution_context()
        finally:
            trt_infer._ctx_pop()

    # Throttle OCR để giảm tải
    last_push = 0.0
    THROTTLE = 0.55

    while not stop_event.is_set():
        try: frame = frame_queue.get(timeout=1)
        except queue.Empty: continue
        try:
            det_out, _ = detect_only(frame, det_engine, det_ctx)
            boxes, r, pad_left, pad_top = det_out
            if len(boxes):
                h, w = frame.shape[:2]
                now = time.time()
                if now - last_push < THROTTLE:
                    continue
                # Lấy tối đa 1 box có conf cao nhất
                order = np.argsort(-boxes[:,4])[:1]
                for idx in order:
                    x1,y1,x2,y2,conf,_ = boxes[idx]
                    # Quy đổi ngược từ toạ độ sau letterbox (640x640) về khung gốc
                    xi1 = int(max(0, min((x1 - pad_left) / max(r, 1e-6), w-1)))
                    yi1 = int(max(0, min((y1 - pad_top)  / max(r, 1e-6), h-1)))
                    xi2 = int(max(0, min((x2 - pad_left) / max(r, 1e-6), w-1)))
                    yi2 = int(max(0, min((y2 - pad_top)  / max(r, 1e-6), h-1)))
                    crop = _expand_and_letterbox(frame, xi1, yi1, xi2, yi2, ratio=0.38)
                    if crop.size:
                        try:
                            # tid đơn giản theo chỉ số idx trong danh sách conf-top
                            ocr_queue.put_nowait((crop, (xi1,yi1,xi2,yi2), int(idx)))
                            last_push = now
                            # Giảm spam: chỉ log debug
                            logger.debug("[DET] pushed crop to OCR")
                        except queue.Full:
                            pass
        except Exception as e:
            logger.error(f"[DET] error: {e}", exc_info=True)
        finally:
            frame_queue.task_done()

def ocr_worker(stop_event, ocr_queue):
    ocr_engine = get_engine("model/LP_ocr_nano_62.engine", "ocr")
    with trt_infer.cuda_lock:
        trt_infer._ctx_push()
        try:
            ocr_ctx = ocr_engine.create_execution_context()
        finally:
            trt_infer._ctx_pop()

    last_plate, last_ts = None, 0.0
    prev_text = None
    unknown_cnt = 0
    MIN_INTERVAL_S = 8.0
    # Ổn định theo thời gian (có thể tắt nếu muốn phản ứng nhanh)
    from collections import deque
    hist = deque(maxlen=6)
    WINDOW_S = 1.5

    while not stop_event.is_set():
        try:
            item = ocr_queue.get(timeout=1)
            if isinstance(item, tuple) and len(item) == 3:
                crop, bbox, track_id = item
            else:
                crop, bbox = item
                track_id = 0
        except queue.Empty: continue

        try:
            text = infer_ocr(ocr_engine, ocr_ctx, crop, input_shape=(1,3,640,640)) or "unknown"
            now = time.time()
            if text != "unknown" and text != prev_text:
                logger.warning(f"[OCR] text: {text}")
                prev_text = text
            if text == "unknown":
                unknown_cnt += 1
                if unknown_cnt % 5 == 0:
                    logger.warning("[OCR] unknown x5")
            else:
                unknown_cnt = 0
            hist.append((text, now))

            def _lev1(a: str, b: str) -> bool:
                # Levenshtein khoảng cách <= 1 cho chuỗi ngắn
                if a == b:
                    return True
                la, lb = len(a), len(b)
                if abs(la - lb) > 1:
                    return False
                # thay thế một ký tự
                if la == lb:
                    diff = sum(1 for i in range(la) if a[i] != b[i])
                    return diff <= 1
                # chèn/xoá một ký tự
                if la > lb:
                    a, b = b, a
                    la, lb = lb, la
                # giờ la == lb-1
                i = j = diff = 0
                while i < la and j < lb:
                    if a[i] == b[j]:
                        i += 1; j += 1
                    else:
                        diff += 1; j += 1
                        if diff > 1:
                            return False
                return True

            def _cluster_majority():
                recent = [t for (t, ts) in hist if now - ts <= WINDOW_S and t != "unknown" and _valid_plate(t)]
                if not recent:
                    return None, 0
                clusters = []  # list[list[str]]
                for t in recent:
                    placed = False
                    for c in clusters:
                        if any(_lev1(t, s) for s in c):
                            c.append(t); placed = True; break
                    if not placed:
                        clusters.append([t])
                # chọn cluster lớn nhất
                best_c = max(clusters, key=lambda c: len(c))
                # chọn đại diện theo mode
                rep_freq = {}
                for t in best_c:
                    rep_freq[t] = rep_freq.get(t, 0) + 1
                rep = max(rep_freq.items(), key=lambda kv: kv[1])[0]
                return rep, len(best_c)

            best_text, cnt = _cluster_majority()
            # Yêu cầu ổn định mạnh hơn: >=3 trong cửa sổ
            if best_text and cnt >= 3 and _valid_plate(best_text):
                cand = best_text
            else:
                cand = None

            if cand:
                if cand != last_plate or (now - last_ts) >= MIN_INTERVAL_S:
                    norm = cand.upper().replace(" ", "").replace("-", "").replace(".", "")
                    # Phân loại ô tô/xe máy theo regex (không ép theo tiền tố)
                    if CAR_PLATE_PATTERN.fullmatch(norm):
                        vehicle_type = "car"
                    elif MOTOR_PLATE_PATTERN.fullmatch(norm):
                        vehicle_type = "motor"
                    else:
                        vehicle_type = "unknown"

                    logger.warning(f"[ACCEPT] plate={norm} type={vehicle_type}")
                    ts = time.strftime("%Y-%m-%d_%H-%M-%S")
                    day_dir = os.path.join(IMG_DIR, time.strftime("%Y-%m-%d"))
                    ensure_dir(day_dir)
                    img_path = save_image(crop, day_dir, f"{ts}_{norm}.jpg")
                    save_plate(norm, img_path, datetime.datetime.now(), vehicle_type)
                    publish_plate(norm, time.strftime("%Y-%m-%dT%H:%M:%S"), vehicle_type)
                    last_plate, last_ts = norm, now
        except Exception as e:
            logger.error(f"[OCR] error: {e}", exc_info=True)
        finally:
            ocr_queue.task_done()