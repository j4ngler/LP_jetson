#!/usr/bin/env python3
import os, sys, subprocess
import torch, onnx, tensorrt as trt

# ===== Cấu hình =====
BASE = "/workspace/projects_minimal/projects_minimal"
YOLO_DIR = f"{BASE}/yolov5"
IMG = 640
OPSET = 12
WORKSPACE_GB = 4
USE_FP16 = True
TORCH_HUB_DIR = "/tmp/torchhub"

PAIRS = [
    # Detection: kỳ vọng output (1, 25200, 6)
    (f"{BASE}/model/LP_detector_nano_61.pt",
     f"{BASE}/model/LP_detector_nano_61.onnx",
     f"{BASE}/model/LP_detector_nano_61.engine"),
    # OCR: kỳ vọng output (1, 25200, 35 = 5+30)
    (f"{BASE}/model/LP_ocr_nano_62.pt",
     f"{BASE}/model/LP_ocr_nano_62.onnx",
     f"{BASE}/model/LP_ocr_nano_62.engine"),
]

# ===== Utils =====
def _suppress_yolov5_git():
    try:
        if YOLO_DIR not in sys.path:
            sys.path.insert(0, YOLO_DIR)
        import importlib
        tu = importlib.import_module("utils.torch_utils")
        tu.git_describe = lambda: ""
        tu.date_modified = lambda: ""
    except Exception:
        pass

def _export_with_hub(pt_path: str, onnx_path: str):
    print(f"[ONNX] Export (hub): {pt_path} -> {onnx_path}")
    torch.hub.set_dir(TORCH_HUB_DIR)
    _suppress_yolov5_git()
    m = torch.hub.load(YOLO_DIR, "custom", path=pt_path, source="local",
                       force_reload=True)  # tránh cache lỗi
    m.eval().cpu()
    try:
        m.model[-1].export = True  # raw head, không NMS
    except Exception:
        pass
    x = torch.randn(1, 3, IMG, IMG)
    torch.onnx.export(
        m, x, onnx_path,
        input_names=["images"], output_names=["output"],
        opset_version=OPSET, do_constant_folding=True,
        export_params=True, dynamic_axes=None  # cố định 640x640
    )
    onnx.checker.check_model(onnx.load(onnx_path))
    print("[ONNX] OK (hub)")

def _export_with_cli(pt_path: str, onnx_path: str):
    print(f"[ONNX] Export (cli): {pt_path} -> {onnx_path}")
    cmd = [
        sys.executable, f"{YOLO_DIR}/export.py",
        "--weights", pt_path,
        "--img", str(IMG),
        "--include", "onnx",
        "--opset", str(OPSET),
        "--device", "cpu",
        "--simplify"
    ]
    # export.py sẽ tạo file .onnx cạnh .pt; di chuyển nếu khác đích
    subprocess.run(cmd, check=True)
    # Tìm onnx sinh ra
    candidate = pt_path.replace(".pt", ".onnx")
    src = candidate if os.path.exists(candidate) else onnx_path
    if src != onnx_path and os.path.exists(src):
        os.replace(src, onnx_path)
    onnx.checker.check_model(onnx.load(onnx_path))
    print("[ONNX] OK (cli)")

def export_onnx(pt_path: str, onnx_path: str):
    try:
        _export_with_hub(pt_path, onnx_path)
    except Exception as e:
        print(f"[ONNX] Hub export failed: {e}\n→ Fallback export.py")
        _export_with_cli(pt_path, onnx_path)

def build_engine(onnx_path: str, engine_path: str):
    print(f"[TRT] Build: {onnx_path} -> {engine_path}")
    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    config = builder.create_builder_config()
    config.max_workspace_size = WORKSPACE_GB * (1 << 30)
    if USE_FP16 and builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)

    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(onnx_path):
        print("[TRT] Parse ONNX failed:")
        for i in range(parser.num_errors):
            print("  ", parser.get_error(i))
        raise RuntimeError("Parse ONNX failed")

    # Khóa input cố định (1,3,640,640)
    inp = network.get_input(0)
    inp.shape = (1, 3, IMG, IMG)

    engine = builder.build_engine(network, config)
    if engine is None:
        raise RuntimeError("Build engine failed")

    with open(engine_path, "wb") as f:
        f.write(engine.serialize())

    print("[TRT] Engine OK")
    print("[TRT] Bindings:")
    for i in range(engine.num_bindings):
        io = "Input" if engine.binding_is_input(i) else "Output"
        print(f"  {io} {i}: {engine.get_binding_name(i)}, shape={engine.get_binding_shape(i)}, dtype={engine.get_binding_dtype(i)}")

def main():
    print("=== Convert Detection + OCR to TensorRT ===")
    os.makedirs(f"{BASE}/model", exist_ok=True)
    for pt, onnx_p, eng in PAIRS:
        if not os.path.exists(pt):
            print(f"[ERR] PT not found: {pt}")
            continue
        try:
            export_onnx(pt, onnx_p)
            build_engine(onnx_p, eng)
        except Exception as e:
            print(f"[ERR] Convert failed for {pt}: {e}")
    print("=== Done ===")

if __name__ == "__main__":
    main()