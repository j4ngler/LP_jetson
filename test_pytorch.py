#!/usr/bin/env python3
import torch
import cv2
import numpy as np
import os

def test_pytorch_detection_mode():
    """Test PyTorch OCR với detection mode"""
    print("=== Testing PyTorch OCR (Detection Mode) ===")
    
    # Load PyTorch model
    pt_path = "/workspace/projects_minimal/projects_minimal/model/LP_ocr_nano_62.pt"
    crop_img = cv2.imread("lp_crop.png")
    
    if crop_img is None:
        print("✗ Cannot read crop image")
        return "unknown"
    
    try:
        # Load PyTorch model
        model = torch.hub.load('./yolov5', 'custom', path=pt_path, source='local')
        model.eval()
        model = model.cpu()
        
        print("✓ PyTorch model loaded")
        
        # Preprocess
        lp_resized = cv2.resize(crop_img, (640, 640))
        lp_rgb = cv2.cvtColor(lp_resized, cv2.COLOR_BGR2RGB)
        lp_input = lp_rgb.transpose(2, 0, 1).astype(np.float32) / 255.0
        lp_input = np.expand_dims(lp_input, axis=0)
        lp_tensor = torch.from_numpy(lp_input).float()
        
        print(f"✓ Input shape: {lp_tensor.shape}")
        
        # PyTorch inference với detection mode
        with torch.no_grad():
            # Gọi model trực tiếp như detection
            results = model(lp_tensor)
        
        print(f"✓ PyTorch results type: {type(results)}")
        
        # Handle tuple output
        if isinstance(results, (tuple, list)):
            print(f"✓ Results is tuple/list with {len(results)} elements")
            for i, result in enumerate(results):
                print(f"  Result {i}: type {type(result)}")
                if hasattr(result, 'shape'):
                    print(f"    Shape: {result.shape}")
            
            # Lấy output đầu tiên có shape
            output = None
            for result in results:
                if hasattr(result, 'shape'):
                    output = result
                    break
            
            if output is None:
                print("✗ No tensor output found")
                return "unknown"
            
            # Convert to numpy
            output_np = output.cpu().numpy().squeeze()
            print(f"✓ Output numpy shape: {output_np.shape}")
            
            # Decode output
            result = decode_detection_output(output_np)
            return result
        
        else:
            print("✗ Unexpected results type")
            return "unknown"
        
    except Exception as e:
        print(f"✗ PyTorch error: {e}")
        import traceback
        traceback.print_exc()
        return "unknown"

def decode_detection_output(output):
    """Decode detection output"""
    print(f"=== Decoding Detection Output ===")
    
    print(f"✓ Output shape: {output.shape}")
    
    # PyTorch model output: (25200, 35)
    if output.shape == (25200, 35):
        print("✓ Detected PyTorch format: (25200, 35)")
        
        # Áp dụng softmax cho class probabilities
        class_probs = torch.softmax(torch.from_numpy(output).float(), dim=1).numpy()
        
        # Lấy class có probability cao nhất cho mỗi detection
        class_ids = np.argmax(class_probs, axis=1)
        max_probs = np.max(class_probs, axis=1)
        
        print(f"✓ Probability ranges: [{max_probs.min():.3f}, {max_probs.max():.3f}]")
        
        # Lọc detections có confidence cao
        high_conf_mask = max_probs > 0.8
        high_conf_indices = np.where(high_conf_mask)[0]
        
        print(f"✓ High confidence detections (>0.8): {len(high_conf_indices)}")
        
        if len(high_conf_indices) == 0:
            print("✗ No high confidence detections")
            return "unknown"
        
        # Lấy top 20 detections theo confidence
        top_indices = high_conf_indices[np.argsort(max_probs[high_conf_indices])[-20:]]
        
        # Decode với deduplication
        result = ""
        seen_chars = set()
        
        for idx in top_indices:
            class_id = int(class_ids[idx])
            prob = max_probs[idx]
            
            if 0 <= class_id < 36:  # 36 ký tự trong charset
                char = get_char_from_class(class_id)
                
                # Bỏ qua ký tự đã thấy
                if char in seen_chars:
                    continue
                
                result += char
                seen_chars.add(char)
                print(f"  '{char}' (class={class_id}, prob={prob:.3f})")
                
                # Giới hạn độ dài
                if len(result) >= 10:
                    break
        
        print(f"✓ Final result: '{result}'")
        return result
    
    return "unknown"

def get_char_from_class(class_id):
    """Lấy ký tự từ class ID"""
    charset = [
        '0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
        'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J',
        'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U',
        'V', 'W', 'X', 'Y', 'Z'
    ]
    
    if 0 <= class_id < len(charset):
        return charset[class_id]
    else:
        return '?'

def test_pytorch_detection_mode_original():
    """Test PyTorch OCR với ảnh gốc (detection mode)"""
    print("=== Testing PyTorch OCR with Original Image (Detection Mode) ===")
    
    # Load ảnh gốc
    image_path = "/workspace/projects_minimal/projects_minimal/bien_so_xe_1.png"
    img = cv2.imread(image_path)
    
    if img is None:
        print(f"✗ Cannot read {image_path}")
        return "unknown"
    
    print(f"✓ Original image shape: {img.shape}")
    
    # Load PyTorch model
    pt_path = "/workspace/projects_minimal/projects_minimal/model/LP_ocr_nano_62.pt"
    
    try:
        # Load PyTorch model
        model = torch.hub.load('./yolov5', 'custom', path=pt_path, source='local')
        model.eval()
        model = model.cpu()
        
        print("✓ PyTorch model loaded")
        
        # Preprocess ảnh gốc
        img_resized = cv2.resize(img, (640, 640))
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        img_input = img_rgb.transpose(2, 0, 1).astype(np.float32) / 255.0
        img_input = np.expand_dims(img_input, axis=0)
        img_tensor = torch.from_numpy(img_input).float()
        
        print(f"✓ Input shape: {img_tensor.shape}")
        
        # PyTorch inference với detection mode
        with torch.no_grad():
            results = model(img_tensor)
        
        # Handle tuple output
        if isinstance(results, (tuple, list)):
            print(f"✓ Results is tuple/list with {len(results)} elements")
            
            # Lấy output đầu tiên có shape
            output = None
            for result in results:
                if hasattr(result, 'shape'):
                    output = result
                    break
            
            if output is None:
                print("✗ No tensor output found")
                return "unknown"
            
            # Convert to numpy
            output_np = output.cpu().numpy().squeeze()
            print(f"✓ Output numpy shape: {output_np.shape}")
            
            # Decode output
            result = decode_detection_output(output_np)
            return result
        
        else:
            print("✗ Unexpected results type")
            return "unknown"
        
    except Exception as e:
        print(f"✗ PyTorch error: {e}")
        import traceback
        traceback.print_exc()
        return "unknown"

if __name__ == "__main__":
    # Test với crop (detection mode)
    result1 = test_pytorch_detection_mode()
    
    # Test với ảnh gốc (detection mode)
    print("\n" + "="*50)
    result2 = test_pytorch_detection_mode_original()
    
    print("\n=== Summary ===")
    print(f"Crop OCR result (detection mode): '{result1}'")
    print(f"Original image OCR result (detection mode): '{result2}'")