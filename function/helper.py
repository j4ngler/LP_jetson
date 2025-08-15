import math
import numpy as np
import cv2

# license plate type classification helper function
def linear_equation(x1, y1, x2, y2):
    b = y1 - (y2 - y1) * x1 / (x2 - x1)
    a = (y1 - b) / x1
    return a, b

def check_point_linear(x, y, x1, y1, x2, y2):
    a, b = linear_equation(x1, y1, x2, y2)
    y_pred = a*x+b
    return(math.isclose(y_pred, y, abs_tol = 3))

# detect character and number in license plate
def read_plate(yolo_license_plate, im):
    LP_type = "1"
    results = yolo_license_plate(im)
    bb_list = results.pandas().xyxy[0].values.tolist()
    if len(bb_list) == 0 or len(bb_list) < 7 or len(bb_list) > 10:
        return "unknown"
    center_list = []
    y_mean = 0
    y_sum = 0
    for bb in bb_list:
        x_c = (bb[0]+bb[2])/2
        y_c = (bb[1]+bb[3])/2
        y_sum += y_c
        center_list.append([x_c,y_c,bb[-1]])

    # find 2 point to draw line
    l_point = center_list[0]
    r_point = center_list[0]
    for cp in center_list:
        if cp[0] < l_point[0]:
            l_point = cp
        if cp[0] > r_point[0]:
            r_point = cp
    for ct in center_list:
        if l_point[0] != r_point[0]:
            if (check_point_linear(ct[0], ct[1], l_point[0], l_point[1], r_point[0], r_point[1]) == False):
                LP_type = "2"

    y_mean = int(int(y_sum) / len(bb_list))
    size = results.pandas().s

    # 1 line plates and 2 line plates
    line_1 = []
    line_2 = []
    license_plate = ""
    if LP_type == "2":
        for c in center_list:
            if int(c[1]) > y_mean:
                line_2.append(c)
            else:
                line_1.append(c)
        for l1 in sorted(line_1, key = lambda x: x[0]):
            license_plate += str(l1[2])
        license_plate += "-"
        for l2 in sorted(line_2, key = lambda x: x[0]):
            license_plate += str(l2[2])
    else:
        for l in sorted(center_list, key = lambda x: x[0]):
            license_plate += str(l[2])
    return license_plate
def nms(boxes, scores, iou_thres=0.4):
    """
    Non-Max Suppression cho YOLO
    boxes: [N, 4], scores: [N]
    """
    indices = []
    boxes = np.array(boxes)
    scores = np.array(scores)

    while len(scores) > 0:
        max_idx = np.argmax(scores)
        indices.append(max_idx)

        if len(scores) == 1:
            break

        # IoU
        xx1 = np.maximum(boxes[max_idx, 0], boxes[:, 0])
        yy1 = np.maximum(boxes[max_idx, 1], boxes[:, 1])
        xx2 = np.minimum(boxes[max_idx, 2], boxes[:, 2])
        yy2 = np.minimum(boxes[max_idx, 3], boxes[:, 3])

        inter_area = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        box_area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        max_area = (boxes[max_idx, 2] - boxes[max_idx, 0]) * (boxes[max_idx, 3] - boxes[max_idx, 1])

        iou = inter_area / (box_area + max_area - inter_area)
        keep = np.where(iou < iou_thres)[0]

        boxes = boxes[keep]
        scores = scores[keep]

    return indices


def decode_yolo_trt(output, conf_thres=0.5, iou_thres=0.4):
    """
    Decode output TensorRT YOLO -> list [x1, y1, x2, y2, conf]
    output: numpy array [num_boxes, 6]
    """
    boxes, scores = [], []
    detections = []

    for det in output:
        x, y, w, h, conf, cls = det
        if conf < conf_thres:
            continue
        x1, y1 = int(x - w / 2), int(y - h / 2)
        x2, y2 = int(x + w / 2), int(y + h / 2)
        boxes.append([x1, y1, x2, y2])
        scores.append(conf)

    keep = nms(boxes, scores, iou_thres)
    for idx in keep:
        detections.append([*boxes[idx], scores[idx]])

    return detections

CHARS = "0123456789ABCDEFGHJKLMNPRSTUVWXYZ-"  # tùy bộ ký tự model OCR

def decode_ocr_output(output):
    """
    Convert logits OCR TensorRT -> text (CTC decoding)
    """
    text = ""
    last_char = ""
    preds = np.argmax(output, axis=2)[0]
    for idx in preds:
        c = CHARS[idx]
        if c != last_char:  # bỏ ký tự lặp
            if c != "-":    # bỏ blank
                text += c
        last_char = c
    return text


def read_plate_trt(engine, context, plate_img):
    """
    OCR biển số bằng TensorRT
    """
    try:
        from trt_infer import infer_trt  # gọi infer chung

        img_resized = cv2.resize(plate_img, (224, 64))  # input OCR
        img_input = img_resized.transpose((2, 0, 1)).astype(np.float32) / 255.0
        img_input = np.expand_dims(img_input, axis=0)

        output = infer_trt(engine, context, img_input)
        lp_text = decode_ocr_output(output)
        return lp_text
    except Exception as e:
        print(f"OCR TensorRT failed: {e}")
        return "unknown"
