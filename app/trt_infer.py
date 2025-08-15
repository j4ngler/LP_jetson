import os
import cv2
import time
import logging
import numpy as np
import tensorrt as trt
import pycuda.driver as cuda
import threading

logger = logging.getLogger("trt_infer")
logger.setLevel(logging.WARNING)

# =============== CUDA context & thread-safety ===============
cuda_lock = threading.Lock()

def init_cuda_context():
    try:
        cuda.init()
        device = cuda.Device(0)
        ctx = device.retain_primary_context()
        logger.info(f"CUDA primary context retained on device: {device.name()}")
        return ctx
    except Exception as e:
        logger.error(f"Failed to initialize CUDA context: {e}")
        return None

_cuda_context = init_cuda_context()

def _ctx_push():
    if _cuda_context:
        _cuda_context.push()

def _ctx_pop():
    if _cuda_context:
        _cuda_context.pop()

# ================== Helpers ==================
def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = x - x.max(axis=axis, keepdims=True)
    ex = np.exp(x)
    return ex / (ex.sum(axis=axis, keepdims=True) + 1e-9)

def _set_binding_shapes(context: trt.IExecutionContext, input_shape):
    try:
        for i in range(context.engine.num_bindings):
            if context.engine.binding_is_input(i):
                shp = context.get_binding_shape(i)
                if -1 in shp:
                    context.set_binding_shape(i, tuple(input_shape))
    except Exception as e:
        logger.warning(f"Set binding shape failed: {e}")

# ================== Buffer Allocation ==================
def allocate_buffers(engine, context):
    inputs, outputs, bindings, host_inputs, host_outputs = [], [], [], [], []
    try:
        for idx in range(engine.num_bindings):
            shp = tuple(context.get_binding_shape(idx))
            if -1 in shp or np.prod(shp) <= 0:
                raise ValueError(f"[allocate_buffers] Invalid binding {idx}: {shp}")
            dtype = trt.nptype(engine.get_binding_dtype(idx))
            host_mem = np.empty(int(np.prod(shp)), dtype=dtype)
            device_mem = cuda.mem_alloc(host_mem.nbytes)
            bindings.append(int(device_mem))
            if engine.binding_is_input(idx):
                inputs.append((host_mem, device_mem)); host_inputs.append(host_mem)
            else:
                outputs.append((host_mem, device_mem)); host_outputs.append(host_mem)
        return inputs, outputs, bindings, host_inputs, host_outputs
    except Exception as e:
        logger.error(f"[allocate_buffers] Failed: {e}")
        for _, d in inputs + outputs:
            try:
                if d:
                    d.free()
            except Exception:
                pass
        raise

# ================== Preprocess ==================
def preprocess_frame(frame, input_shape):
    if frame is None or frame.size == 0:
        logger.warning("Empty frame input"); return None
    try:
        _, C, H, W = input_shape
        if frame.ndim == 3:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, (W, H))
            frame = frame.transpose(2, 0, 1)[None, ...].astype(np.float32)
        elif frame.ndim == 4:
            # NCHW
            if frame.shape[1] == 3 and frame.shape[-1] != 3:
                if frame.shape[2] != H or frame.shape[3] != W:
                    frame = np.array(
                        [cv2.resize(f.transpose(1, 2, 0), (W, H)).transpose(2, 0, 1) for f in frame],
                        np.float32
                    )
                else:
                    frame = frame.astype(np.float32)
            # NHWC
            else:
                if frame.shape[1] != H or frame.shape[2] != W:
                    frame = np.array([cv2.resize(f, (W, H)) for f in frame], np.float32)
                frame = frame.transpose(0, 3, 1, 2)
        else:
            logger.error(f"Unsupported frame shape: {getattr(frame,'shape',None)}")
            return None
        if frame.max() > 1.0:
            frame /= 255.0
        return frame
    except Exception as e:
        logger.error(f"Preprocessing failed: {e}")
        return None

# ================== Inference ==================
def infer_trt(engine, context, frame, input_shape=(1, 3, 640, 640)):
    try:
        if not (isinstance(frame, np.ndarray) and frame.ndim == 4 and tuple(frame.shape) == tuple(input_shape)):
            frame = preprocess_frame(frame, input_shape)
            if frame is None: return None
        with cuda_lock:
            _ctx_push()
            try:
                _set_binding_shapes(context, input_shape)
                inputs, outputs, bindings, host_inputs, host_outputs = allocate_buffers(engine, context)
                np.copyto(host_inputs[0], frame.ravel())
                cuda.memcpy_htod(inputs[0][1], host_inputs[0])
                t0 = time.time()
                context.execute_v2(bindings)
                infer_ms = (time.time() - t0) * 1000.0
                results = []
                for host_mem, _device_mem in outputs:
                    cuda.memcpy_dtoh(host_mem, _device_mem)
                    results.append(host_mem.copy())
                logger.debug(f"Infer time: {infer_ms:.2f} ms")
                return results
            finally:
                try:
                    for _, d in inputs + outputs:
                        if d: d.free()
                except Exception:
                    pass
                _ctx_pop()
    except Exception as e:
        logger.error(f"Inference error: {e}")
        return None

# ================== OCR Decode ==================
def _grid_xy_for_N(N: int):
    levels = []
    if N == 25200: levels = [(80, 8), (40, 16), (20, 32)]
    elif N == 19200: levels = [(80, 8)]
    elif N == 4800:  levels = [(40, 16)]
    elif N == 1200:  levels = [(20, 32)]
    else: return None, None
    xs, ys = [], []
    for g, s in levels:
        gx = np.tile(np.arange(g), (g, 1))
        gy = gx.T
        gx = np.tile(gx.ravel(), 3)
        gy = np.tile(gy.ravel(), 3)
        xs.append((gx + 0.5) * s)
        ys.append((gy + 0.5) * s)
    return np.concatenate(xs).astype(np.float32), np.concatenate(ys).astype(np.float32)

def decode_ocr_output(output):
    """Decoder tối giản cho mô hình 30 lớp (F=35)."""
    try:
        arr = np.asarray(output, np.float32)
        if arr.ndim > 2:
            arr = arr.reshape(-1, arr.shape[-1])
        if arr.shape[1] != 35 or arr.size == 0:
            return ""

        x, y = arr[:, 0].astype(np.float32), arr[:, 1].astype(np.float32)
        obj = 1.0 / (1.0 + np.exp(-arr[:, 4]))
        probs = _softmax(arr[:, 5:], 1)
        ids = probs.argmax(1)
        conf = probs.max(1) * obj

        m = conf > 0.15
        if not np.any(m):
            return ""
        x, y, ids = x[m], y[m], ids[m]
        ym = np.median(y)
        k = np.ones_like(y, dtype=bool)
        x, y, ids = x[k], y[k], ids[k]
        if x.size == 0:
            return ""
        o = np.argsort(x); x, y, ids = x[o], y[o], ids[o]

        DIGITS = "0123456789"
        LETTERS = "ABCDEFGHJKLMNPQRSTUVW"
        def id2ch(i: int) -> str:
            return DIGITS[i] if i < 10 else (LETTERS[i - 10] if 0 <= i - 10 < 20 else "")

        # Chuỗi một dòng (cluster theo X)
        seq, last = [], -1e9
        for xi, ci in zip(x, ids):
            if xi - last < 7.0:
                continue
            ch = id2ch(int(ci))
            if ch:
                seq.append(ch); last = xi
            if len(seq) >= 10:
                break
        s = ("".join(seq)).upper()
        sn = s.replace(" ", "").replace("-", "").replace(".", "")

        import re
        pat_car = re.compile(r"^\d{2}[A-Z]\d{5}$")
        pat_moto = re.compile(r"^(?:\d{2}[A-Z]{2}\d{5}|\d{2}[A-Z]\d{6}|\d{2}[A-Z]\d{5})$")
        if s and (pat_car.fullmatch(sn) or pat_moto.fullmatch(sn)):
            return sn

        # Hai dòng tối giản
        ysplit = np.median(y)
        top = [(xi, id2ch(int(ci))) for xi, yi, ci in zip(x, y, ids) if yi < ysplit]
        bot = [(xi, id2ch(int(ci))) for xi, yi, ci in zip(x, y, ids) if yi >= ysplit]
        top = [c for _, c in sorted(top)]
        bot = [c for _, c in sorted(bot)]
        head3, head4 = top[:3], top[:4]
        tail5 = [c for c in bot if c.isdigit()][:5]
        tail4 = [c for c in bot if c.isdigit()][:4]
        for head, tail in ((head3, tail5), (head4, tail5), (head3, tail4)):
            cand = ("".join(head + tail)).upper()
            if pat_car.fullmatch(cand) or pat_moto.fullmatch(cand):
                return cand
        # Fallback: trả greedy chưa hợp lệ để quan sát, nếu đủ dài
        if len(sn) >= 6:
            return sn
        return ""
    except Exception:
        return ""

# ================== High-level OCR ==================
def infer_ocr(engine, context, frame, input_shape=(1, 3, 640, 640)):
    try:
        # Tăng tương phản và sắc nét nhẹ cho crop OCR để giúp phân biệt ký tự
        def _enhance_for_ocr(img):
            try:
                if img is None or getattr(img, 'size', 0) == 0:
                    return img
                # CLAHE trên kênh L (LAB)
                lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
                l, a, b = cv2.split(lab)
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                l2 = clahe.apply(l)
                lab2 = cv2.merge((l2, a, b))
                img2 = cv2.cvtColor(lab2, cv2.COLOR_LAB2BGR)
                # Unsharp mask nhẹ
                blur = cv2.GaussianBlur(img2, (0, 0), 1.0)
                sharp = cv2.addWeighted(img2, 1.5, blur, -0.5, 0)
                return sharp
            except Exception:
                return img

        frame = _enhance_for_ocr(frame)
        outputs = infer_trt(engine, context, frame, input_shape)
        if not outputs: return ""
        # Cố định mô hình 30 lớp ký tự: F = 5 + 30 = 35
        POSSIBLE_F = (35,)
        best = None  # (N, F, array)
        for t in outputs:
            arr = np.asarray(t).ravel()
            if arr.size == 0:
                continue
            for F in POSSIBLE_F:
                if arr.size % F:
                    continue
                N = arr.size // F
                if N in (1200, 4800, 19200, 25200):
                    shaped = arr.reshape(N, F)
                    if (best is None) or (N > best[0]):
                        best = (N, F, shaped)
        if best is None:
            return ""
        raw = best[2]
        logger.debug(f"OCR out shape={raw.shape}, dtype=float32, size={raw.size}")
        res = decode_ocr_output(raw) or ""
        if not res:
            # Debug tối giản: in chuỗi greedy trước regex để chẩn đoán
            try:
                arr = raw.astype(np.float32)
                x = arr[:, 0]; y = arr[:, 1]
                obj = 1.0 / (1.0 + np.exp(-arr[:, 4]))
                probs = _softmax(arr[:, 5:], 1)
                ids = probs.argmax(1)
                conf = probs.max(1) * obj
                m = conf > 0.20
                x, y, ids = x[m], y[m], ids[m]
                if x.size:
                    ym = np.median(y)
                    k = np.abs(y - ym) <= 40.0
                    x, ids = x[k], ids[k]
                    order = np.argsort(x)
                    x, ids = x[order], ids[order]
                    DIGITS = "0123456789"
                    LETTERS = "ABCDEFGHJKLMNPRSTUVXYZ"  # rộng hơn để debug
                    def id2ch(i: int) -> str:
                        return DIGITS[i] if i < 10 else (LETTERS[i-10] if 0 <= i-10 < len(LETTERS) else "")
                    seq, last = [], -1e9
                    for xi, ci in zip(x, ids):
                        if xi - last < 7.0: continue
                        ch = id2ch(int(ci))
                        if ch:
                            seq.append(ch); last = xi
                        if len(seq) >= 10: break
                    dbg = ("".join(seq)).upper()
                    if dbg:
                        logger.warning(f"[OCRDBG] greedy='{dbg}'")
            except Exception:
                pass
        return res
    except Exception as e:
        logger.error(f"OCR inference failed: {e}")
        return ""

# ================== Engine Validation ==================
def validate_engine(engine_path):
    try:
        if not os.path.exists(engine_path):
            logger.error(f"Engine file not found: {engine_path}"); return False
        with open(engine_path, "rb") as f:
            blob = f.read()
        if len(blob) == 0:
            logger.error(f"Empty engine file: {engine_path}"); return False
        logger.info(f"Engine file valid: {engine_path} ({len(blob)} bytes)")
        return True
    except Exception as e:
        logger.error(f"Engine validation failed: {e}")
        return False