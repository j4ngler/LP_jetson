#!/usr/bin/env python3
import os
import cv2
import numpy as np
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit
import time

# Charset 36 ký tự (fallback)
CHARSET = [
    '0','1','2','3','4','5','6','7','8','9',
    'A','B','C','D','E','F','G','H','I',
    'K','L','M','N','P','Q','R','S','T','U',
    'V'
]

def allocate_buffers(engine, context):
    """Allocate buffers for TensorRT engine"""
    inputs, outputs, bindings = [], [], []
    host_inputs, host_outputs = [], []

    for i in range(engine.num_bindings):
        name = engine.get_binding_name(i)
        shape = context.get_binding_shape(i)
        if -1 in shape:
            shape = tuple(s if s != -1 else 1 for s in shape)
            context.set_binding_shape(i, shape)

        dtype = trt.nptype(engine.get_binding_dtype(i))
        size = int(np.prod(shape))
        host_mem = np.empty(size, dtype=dtype)
        device_mem = cuda.mem_alloc(host_mem.nbytes)

        bindings.append(int(device_mem))
        if engine.binding_is_input(i):
            inputs.append((host_mem, device_mem))
            host_inputs.append(host_mem)
        else:
            outputs.append((host_mem, device_mem))
            host_outputs.append(host_mem)

    return inputs, outputs, bindings, host_inputs, host_outputs

def analyze_output_format(total_elements):
    """Phân tích output format dựa trên số elements"""
    print(f"=== Analyzing output: {total_elements} elements ===")
    possible_formats = [
        (16800, 40),  # 672000
        (8400, 80),   # 672000
        (25200, 26),  # 655200
        (25200, 27),  # 680400
    ]
    for num_boxes, features in possible_formats:
        if num_boxes * features == total_elements:
            print(f"✓ Found format: {num_boxes} boxes × {features} features")
            return (num_boxes, features)
    print(f"✗ Unknown format for {total_elements} elements")
    return None

def letterbox(img, new_shape=(640, 640), color=(114, 114, 114)):
    h0, w0 = img.shape[:2]
    r = min(new_shape[0] / h0, new_shape[1] / w0)
    new_unpad = (int(round(w0 * r)), int(round(h0 * r)))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
    dw, dh = dw / 2, dh / 2
    img_resized = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    out = cv2.copyMakeBorder(img_resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return out

def decode_ocr_output_simple(output, charset=CHARSET):
    """Giữ nguyên (không khuyến nghị dùng)"""
    print(f"=== Decoding OCR Output (Detection Mode - Simple) ===")
    total_elements = output.shape[0]
    format_info = analyze_output_format(total_elements)
    if format_info is None:
        return "unknown"
    num_boxes, features = format_info
    output_reshaped = output.reshape(num_boxes, features)
    if features < 6:
        return "unknown"

    x_coords_raw = output_reshaped[:, 0]
    y_coords_raw = output_reshaped[:, 1]
    confidences_raw = output_reshaped[:, 4]
    class_ids_raw = output_reshaped[:, 5]
    confidences = 1.0 / (1.0 + np.exp(-confidences_raw))

    x_coords = (x_coords_raw + 11.0) * 640 / 22.0
    y_coords = (y_coords_raw + 11.0) * 640 / 22.0

    high = confidences > 0.5
    idxs = np.where(high)[0]
    print(f"✓ High confidence detections (>0.5): {len(idxs)}")
    if len(idxs) == 0:
        return "unknown"

    dets = []
    for i in idxs:
        cid = int(class_ids_raw[i] + 36) if class_ids_raw[i] < 0 else int(class_ids_raw[i])
        if 0 <= cid < len(charset):
            dets.append({"xmin": x_coords[i], "ymin": y_coords[i], "confidence": confidences[i], "class": cid})
    dets.sort(key=lambda d: d["xmin"])

    res = ""
    for d in dets:
        res += charset[d["class"]]
        if len(res) >= 10:
            break
    print(f"✓ Final result: '{res}'")
    return res if res else "unknown"

def decode_ocr_output_filtered(output, charset=CHARSET):
    """Detection-mode: obj×class, chọn hàng Y dày nhất, ghép theo X với khoảng cách thích nghi."""
    print("=== Decoding OCR Output (Adaptive) ===")
    flat = output.ravel().astype(np.float32)
    total = flat.size
    fmt = analyze_output_format(total)
    if fmt is None:
        return "unknown"
    num_boxes, features = fmt
    if features < 6:
        return "unknown"

    arr = flat.reshape(num_boxes, features)
    x_raw, y_raw = arr[:, 0], arr[:, 1]
    obj_logit = arr[:, 4]
    cls_logits = arr[:, 5:]

    # Charset theo số lớp
    num_classes = cls_logits.shape[1]
    charset_35 = list("0123456789ABCDEFGHIKLMNPQRSTUVWXYZ")
    charset_36 = list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    charset = charset_35 if num_classes == 35 else charset_36

    # obj × class
    obj = 1.0 / (1.0 + np.exp(-obj_logit))
    cls_prob = 1.0 / (1.0 + np.exp(-cls_logits))
    cls_id = np.argmax(cls_prob, axis=1)
    cls_conf = cls_prob[np.arange(num_boxes), cls_id]
    score = obj * cls_conf

    # Chuẩn hoá toạ độ theo mapping đã dùng
    scale = 640.0 / 22.0
    x = (x_raw + 11.0) * scale
    y = (y_raw + 11.0) * scale

    # Lọc theo score (nới nhẹ)
    keep = score > 0.18
    if not np.any(keep):
        return "unknown"
    x, y, score, cls_id = x[keep], y[keep], score[keep], cls_id[keep]

    # Chọn dải Y dày nhất
    bins = 24
    hist, edges = np.histogram(y, bins=bins)
    yi = np.argmax(hist)
    y_center = 0.5 * (edges[yi] + edges[yi+1])
    y_tol = 22.0
    keep = np.abs(y - y_center) <= y_tol
    x, y, score, cls_id = x[keep], y[keep], score[keep], cls_id[keep]
    if x.size == 0:
        return "unknown"

    # Sắp trái→phải
    order = np.argsort(x)
    x, score, cls_id = x[order], score[order], cls_id[order]

    # Ước lượng khoảng cách ký tự điển hình
    if x.size >= 3:
        dx = np.diff(x)
        dx_med = np.median(dx[(dx > 0)])
    else:
        dx_med = 12.0
    dx_min = max(6.0, 0.5 * dx_med)
    dx_max = min(40.0, 2.0 * dx_med)

    # Duyệt trái→phải, nếu hai điểm quá gần giữ điểm có score cao hơn,
    # nếu khoảng cách hợp lý thì nhận ký tự
    result = []
    last_x = -1e9
    last_idx = -1
    for i in range(x.size):
        xi, si, ci = x[i], score[i], cls_id[i]

        if xi - last_x < dx_min:
            # quá gần ký tự trước: giữ cái có score cao hơn
            if result and si > score[last_idx]:
                result[-1] = charset[ci] if 0 <= ci < len(charset) else result[-1]
                last_x = xi
                last_idx = i
            continue

        # nếu khoảng cách quá lớn nhưng vẫn trên cùng hàng, vẫn cho phép (khoảng trống giữa nhóm)
        if 0 <= ci < len(charset):
            result.append(charset[ci])
            last_x = xi
            last_idx = i
            if len(result) >= 10:
                break

    text = "".join(result)
    print(f"✓ Final result: '{text}'")
    return text if text else "unknown"
def test_ocr_engine(engine_path, img_crop):
    """Test OCR engine với ảnh đã crop từ detection"""
    print("=== Testing OCR Engine ===")
    try:
        logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, 'rb') as f, trt.Runtime(logger) as runtime:
            engine = runtime.deserialize_cuda_engine(f.read())
        context = engine.create_execution_context()

        inputs, outputs, bindings = [], [], []
        for i in range(engine.num_bindings):
            size = trt.volume(engine.get_binding_shape(i)) * engine.max_batch_size
            dtype = trt.nptype(engine.get_binding_dtype(i))
            host_mem = cuda.pagelocked_empty(size, dtype)
            device_mem = cuda.mem_alloc(host_mem.nbytes)
            bindings.append(int(device_mem))
            if engine.binding_is_input(i):
                inputs.append((host_mem, device_mem))
            else:
                outputs.append((host_mem, device_mem))

        # Letterbox về 640x640 (giữ tỉ lệ)
        h, w = img_crop.shape[:2]
        scale = 3 if max(h, w) < 120 else 2 if max(h, w) < 200 else 1
        if scale > 1:
            img_up = cv2.resize(img_crop, (w*scale, h*scale), interpolation=cv2.INTER_CUBIC)
        else:
            img_up = img_crop
        img_lb = letterbox(img_crop, (640, 640))
        img_rgb = cv2.cvtColor(img_lb, cv2.COLOR_BGR2RGB)
        img_input = img_rgb.transpose(2, 0, 1).astype(np.float32) / 255.0
        img_input = np.expand_dims(img_input, axis=0)
        print(f"✓ Input shape: {img_input.shape}")

        np.copyto(inputs[0][0], img_input.ravel())
        cuda.memcpy_htod(inputs[0][1], inputs[0][0])

        t1 = time.time()
        context.execute_v2(bindings)
        t2 = time.time()
        print(f"✓ Inference time: {(t2 - t1) * 1000:.2f} ms")

        for host_mem, device_mem in outputs:
            cuda.memcpy_dtoh(host_mem, device_mem)
        output = outputs[0][0]
        print(f"✓ Output shape: {output.shape}")

        # Decode detection-mode
        result = decode_ocr_output_filtered(output)
        return result

    except Exception as e:
        print(f"✗ Error: {e}")
        import traceback; traceback.print_exc()
        return "unknown"

def test_detection_engine(engine_path, img):
    """Test detection engine"""
    print("=== Testing Detection Engine ===")
    try:
        logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, 'rb') as f, trt.Runtime(logger) as runtime:
            engine = runtime.deserialize_cuda_engine(f.read())
        context = engine.create_execution_context()
        inputs, outputs, bindings, host_inputs, host_outputs = allocate_buffers(engine, context)

        img_resized = cv2.resize(img, (640, 640))
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        img_input = img_rgb.transpose(2, 0, 1).astype(np.float32) / 255.0
        img_input = np.expand_dims(img_input, axis=0)

        np.copyto(host_inputs[0], img_input.ravel())
        cuda.memcpy_htod(inputs[0][1], host_inputs[0])

        t1 = time.time()
        context.execute_v2(bindings)
        t2 = time.time()
        print(f"✓ Detection time: {(t2 - t1) * 1000:.2f} ms")

        for host_mem, device_mem in outputs:
            cuda.memcpy_dtoh(host_mem, device_mem)

        det_output = host_outputs[-1]
        print(f"✓ Detection output shape: {det_output.shape}")

        if len(det_output.shape) == 1:
            total_elements = det_output.shape[0]
            if total_elements == 151200:  # 25200 * 6
                det_output = det_output.reshape(25200, 6)
                print(f"✓ Reshaped to: {det_output.shape}")

        # Lọc detections có confidence cao
        conf_thres = 0.5
        detections = []
        for box in det_output:
            if len(box) >= 6:
                x_center, y_center, width, height, conf, class_id = box[:6]
                if conf > conf_thres:
                    x1 = x_center - width / 2
                    y1 = y_center - height / 2
                    x2 = x_center + width / 2
                    y2 = y_center + height / 2
                    detections.append([x1, y1, x2, y2, conf, class_id])

        print(f"✓ High confidence detections: {len(detections)}")
        if len(detections) > 0:
            best_detection = max(detections, key=lambda x: x[4])
            x1, y1, x2, y2, conf, cls = best_detection

            print(f"✓ Best detection: x1={x1:.1f}, y1={y1:.1f}, x2={x2:.1f}, y2={y2:.1f}, conf={conf:.3f}")

            x1 = max(0, min(x1, 639))
            y1 = max(0, min(y1, 639))
            x2 = max(0, min(x2, 639))
            y2 = max(0, min(y2, 639))

            crop = img_resized[int(y1):int(y2), int(x1):int(x2)]
            print(f"✓ Crop shape: {crop.shape}")
            return crop

        return None

    except Exception as e:
        print(f"✗ Detection error: {e}")
        return None

def main():
    print("=== TensorRT OCR Pipeline (Jetson) ===")
    print("=" * 60)
    det_engine = "/workspace/projects_minimal/projects_minimal/model/LP_detector_nano_61.engine"
    ocr_engine = "/workspace/projects_minimal/projects_minimal/model/LP_ocr_nano_62.engine"
    image_path = "/workspace/projects_minimal/projects_minimal/bien_so_xe_1.png"

    img = cv2.imread(image_path)
    if img is None:
        print(f"✗ Cannot read image: {image_path}")
        return
    print(f"✓ Original image shape: {img.shape}")

    crop = test_detection_engine(det_engine, img)
    if crop is None:
        print("✗ Detection failed. Cannot proceed to OCR.")
        return

    cv2.imwrite("lp_crop.png", crop)
    print("✓ Saved cropped license plate to: lp_crop.png")

    result = test_ocr_engine(ocr_engine, crop)
    print("\n=== Final OCR Result ===")
    print(f"OCR Output: '{result}'")

if __name__ == "__main__":
    main()