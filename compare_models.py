#!/usr/bin/env python3
import os
import cv2
import numpy as np
import torch
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit
import time

CHARSET = [
    '0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
    'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J',
    'K', 'L', 'M', 'N', 'P', 'Q', 'R', 'S', 'T', 'U',
    'V', 'W', 'X', 'Y', 'Z'
]

def allocate_buffers(engine, context):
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

def decode_ocr_output(ocr_output, charset=CHARSET):
    """Decode OCR output với softmax"""
    # Áp dụng softmax để chuyển logits thành probabilities
    import torch
    ocr_tensor = torch.from_numpy(ocr_output)
    
    # Convert Half to Float32 nếu cần
    if ocr_tensor.dtype == torch.float16:
        ocr_tensor = ocr_tensor.float()
        print(f"✓ Converted Half to Float32")
    
    probabilities = torch.softmax(ocr_tensor, dim=1).numpy()

    pred_indices = np.argmax(probabilities, axis=1)
    
    # CTC decoding với threshold cao hơn
    filtered_indices = []
    prev_idx = -1
    for i, idx in enumerate(pred_indices):
        prob = probabilities[i, idx]
        # Chỉ lấy ký tự có confidence > 0.8 và khác blank
        if idx != prev_idx and idx != 0 and prob > 0.8:
            filtered_indices.append(idx)
        prev_idx = idx
    
    # Giới hạn độ dài (biển số VN thường 7-9 ký tự)
    if len(filtered_indices) > 10:
        filtered_indices = filtered_indices[:10]
    
    # Map với charset
    result = ""
    for idx in filtered_indices:
        if idx < len(charset):
            result += charset[idx]
    
    return result, filtered_indices, probabilities

def preprocess_image(image_path, target_size=(128, 128)):
    """Preprocess ảnh cho cả PT và Engine"""
    print(f"=== Preprocessing Image ===")
    
    # Load ảnh
    img = cv2.imread(image_path)
    if img is None:
        print(f"✗ Không đọc được ảnh: {image_path}")
        return None
    
    print(f"✓ Original image shape: {img.shape}")
    print(f"✓ Original min/max: {img.min()}/{img.max()}")
    
    # Resize
    img_resized = cv2.resize(img, target_size)
    print(f"✓ Resized shape: {img_resized.shape}")
    
    # BGR to RGB
    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
    
    # Normalize
    img_normalized = img_rgb.astype(np.float32) / 255.0
    print(f"✓ Normalized min/max: {img_normalized.min():.4f}/{img_normalized.max():.4f}")
    print(f"✓ Normalized mean/std: {img_normalized.mean():.4f}/{img_normalized.std():.4f}")
    
    # Transpose for PyTorch format (C, H, W)
    img_transposed = img_normalized.transpose(2, 0, 1)
    print(f"✓ Transposed shape: {img_transposed.shape}")
    
    # Add batch dimension
    img_batch = np.expand_dims(img_transposed, axis=0)
    print(f"✓ Batch shape: {img_batch.shape}")
    
    # Lưu ảnh để kiểm tra
    cv2.imwrite("debug_preprocessed.png", img_resized)
    print("✓ Saved preprocessed image: debug_preprocessed.png")
    
    return img_batch

def test_pt_model(image_input, model_path):
    """Test với PyTorch model"""
    print(f"\n=== Testing PyTorch Model ===")
    print(f"Model path: {model_path}")
    
    try:
        # Load model
        model = torch.hub.load('./yolov5', 'custom', path=model_path, source='local')
        model.eval()
        print("✓ Model loaded successfully")
        
        # Convert to tensor
        img_tensor = torch.from_numpy(image_input).float()
        print(f"✓ Input tensor shape: {img_tensor.shape}")
        
        # Inference
        t1 = time.time()
        with torch.no_grad():
            output = model(img_tensor)
        t2 = time.time()
        
        print(f"✓ PT inference time: {(t2-t1)*1000:.2f} ms")
        
        # Process output
        if isinstance(output, (tuple, list)):
            output = output[0]
        ocr_output = output.cpu().numpy().squeeze()
        
        print(f"✓ PT output shape: {ocr_output.shape}")
        print(f"✓ PT output dtype: {ocr_output.dtype}")
        
        # Reshape if needed
        if len(ocr_output.shape) == 1:
            ocr_output = ocr_output.reshape(-1, len(CHARSET))
            print(f"✓ Reshaped to: {ocr_output.shape}")
        
        # Convert Half to Float32 nếu cần
        if ocr_output.dtype == np.float16:
            ocr_output = ocr_output.astype(np.float32)
            print(f"✓ Converted Half to Float32")
        
        # Decode
        result, indices, probs = decode_ocr_output(ocr_output)
        print(f"✓ PT result: '{result}'")
        print(f"✓ PT indices: {indices}")
        
        return result, indices, probs, ocr_output
        
    except Exception as e:
        print(f"✗ PT model error: {e}")
        import traceback
        traceback.print_exc()
        return None, None, None, None

def test_engine_model(image_input, engine_path):
    """Test với TensorRT engine"""
    print(f"\n=== Testing TensorRT Engine ===")
    print(f"Engine path: {engine_path}")
    
    try:
        # Load engine
        TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as f, trt.Runtime(TRT_LOGGER) as rt:
            engine = rt.deserialize_cuda_engine(f.read())
        
        context = engine.create_execution_context()
        inputs, outputs, bindings, host_inputs, host_outputs = allocate_buffers(engine, context)
        
        print("✓ Engine loaded successfully")
        
        # Prepare input
        np.copyto(host_inputs[0], image_input.ravel())
        cuda.memcpy_htod(inputs[0][1], host_inputs[0])
        
        # Inference
        t1 = time.time()
        context.execute_v2(bindings)
        t2 = time.time()
        
        print(f"✓ Engine inference time: {(t2-t1)*1000:.2f} ms")
        
        # Get output
        for host_mem, device_mem in outputs:
            cuda.memcpy_dtoh(host_mem, device_mem)
        
        ocr_output = host_outputs[-1]
        print(f"✓ Engine output shape: {ocr_output.shape}")
        
        # Reshape if needed
        if len(ocr_output.shape) == 1:
            ocr_output = ocr_output.reshape(-1, len(CHARSET))
            print(f"✓ Reshaped to: {ocr_output.shape}")
        
        # Decode
        result, indices, probs = decode_ocr_output(ocr_output)
        print(f"✓ Engine result: '{result}'")
        print(f"✓ Engine indices: {indices}")
        
        return result, indices, probs, ocr_output
        
    except Exception as e:
        print(f"✗ Engine error: {e}")
        import traceback
        traceback.print_exc()
        return None, None, None, None

def compare_results(pt_result, pt_indices, pt_probs, engine_result, engine_indices, engine_probs):
    """So sánh kết quả giữa PT và Engine"""
    print(f"\n=== Compare Results ===")
    
    print(f"PyTorch result: '{pt_result}'")
    print(f"Engine result:  '{engine_result}'")
    
    if pt_result == engine_result:
        print("✅ Results are IDENTICAL!")
    else:
        print("❌ Results are DIFFERENT!")
    
    print(f"\nPyTorch indices: {pt_indices}")
    print(f"Engine indices:  {engine_indices}")
    
    # So sánh probabilities
    if pt_probs is not None and engine_probs is not None:
        print(f"\n=== Probability Comparison ===")
        
        # So sánh top 5 ký tự
        target_chars = ['3', '7', 'A', '5', '0', '1', '2']
        for char in target_chars:
            if char in CHARSET:
                idx = CHARSET.index(char)
                pt_max = np.max(pt_probs[:, idx]) if idx < pt_probs.shape[1] else 0
                engine_max = np.max(engine_probs[:, idx]) if idx < engine_probs.shape[1] else 0
                print(f"'{char}' (idx={idx}): PT={pt_max:.3f}, Engine={engine_max:.3f}")

def main():
    print("=== Compare PT vs Engine Models ===")
    print("=" * 50)
    
    # Paths
    image_path = "lp_crop.png"  # Ảnh crop biển số
    pt_model_path = "model/LP_ocr_nano_62.pt"
    engine_path = "model/LP_ocr_nano_62.engine"
    
    # Check files
    if not os.path.exists(image_path):
        print(f"✗ Image not found: {image_path}")
        return
    
    if not os.path.exists(pt_model_path):
        print(f"✗ PT model not found: {pt_model_path}")
        return
    
    if not os.path.exists(engine_path):
        print(f"✗ Engine not found: {engine_path}")
        return
    
    # Preprocess image
    image_input = preprocess_image(image_path)
    if image_input is None:
        return
    
    # Test PT model
    pt_result, pt_indices, pt_probs, pt_output = test_pt_model(image_input, pt_model_path)
    
    # Test Engine model
    engine_result, engine_indices, engine_probs, engine_output = test_engine_model(image_input, engine_path)
    
    # Compare results
    if pt_result is not None and engine_result is not None:
        compare_results(pt_result, pt_indices, pt_probs, engine_result, engine_indices, engine_probs)
    
    print(f"\n{'='*50}")
    print("Comparison completed!")

if __name__ == "__main__":
    main()