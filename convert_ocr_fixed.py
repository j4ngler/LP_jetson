#!/usr/bin/env python3
import torch
import tensorrt as trt
import os
import subprocess

def convert_ocr_fixed():
    """Convert OCR model với FP16"""
    print("=== Convert OCR Model (FP16) ===")
    
    pt_path = 'model/LP_ocr_nano_62.pt'
    onnx_path = 'model/LP_ocr_nano_62.onnx'
    engine_path = 'model/LP_ocr_nano_62.engine'
    
    try:
        # 1. Export ONNX với opset 11
        print("Exporting ONNX with opset 11...")
        model = torch.hub.load('./yolov5', 'custom', path=pt_path, source='local')
        model.eval()
        
        # Đưa model về CPU
        model = model.cpu()
        print("✓ Model moved to CPU")
        
        # Tạo dummy input trên CPU
        dummy_input = torch.randn(1, 3, 640, 640, device='cpu')
        print("✓ Dummy input created on CPU")
        
        torch.onnx.export(
            model, dummy_input, onnx_path,
            input_names=["images"], 
            output_names=["output"],
            opset_version=11,  # Dùng opset 11
            do_constant_folding=True,
            export_params=True,
            verbose=False
        )
        print("✓ ONNX exported with opset 11")
        
        # 2. Convert to TensorRT với FP16
        print("Building TensorRT engine...")
        logger = trt.Logger(trt.Logger.ERROR)
        builder = trt.Builder(logger)
        config = builder.create_builder_config()
        
        # Enable FP16
        if builder.platform_has_fast_fp16:
            config.set_flag(trt.BuilderFlag.FP16)
            print("✓ FP16 enabled")
        else:
            print("⚠ FP16 not supported, using FP32")
        
        config.max_workspace_size = 4 * 1 << 30
        
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
        parser = trt.OnnxParser(network, logger)
        
        with open(onnx_path, 'rb') as model:
            parser.parse(model.read())
        
        engine = builder.build_engine(network, config)
        with open(engine_path, 'wb') as f:
            f.write(engine.serialize())
        
        engine_size = os.path.getsize(engine_path) / (1024 * 1024)
        print(f"✓ Engine created: {engine_size:.2f} MB")
        return True
        
    except Exception as e:
        print(f"✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    convert_ocr_fixed()