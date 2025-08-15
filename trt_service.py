import zmq
import numpy as np
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit  # Automatically create CUDA context

# ====== TensorRT configuration ======
TRT_ENGINE_PATH = "model/LP_detector_nano_61.engine"  # Path to the TensorRT engine file

# ====== Load TensorRT engine ======
logger = trt.Logger(trt.Logger.INFO)
with open(TRT_ENGINE_PATH, "rb") as f, trt.Runtime(logger) as runtime:
    engine = runtime.deserialize_cuda_engine(f.read())

context = engine.create_execution_context()

# ====== Print engine binding information ======
print("\n[INFO] Engine bindings:")
for i in range(engine.num_bindings):
    print(f"  {i}: name={engine.get_binding_name(i)}, shape={engine.get_binding_shape(i)}")

# ====== Allocate buffers ======
input_binding_idx = 0   # Assuming binding 0 is input
output_binding_idx = 1  # Assuming binding 1 is output

input_shape = engine.get_binding_shape(input_binding_idx)
output_shape = engine.get_binding_shape(output_binding_idx)

input_size = trt.volume(input_shape) * np.dtype(np.float32).itemsize
output_size = trt.volume(output_shape) * np.dtype(np.float32).itemsize

d_input = cuda.mem_alloc(input_size)
d_output = cuda.mem_alloc(output_size)

h_output = np.empty(trt.volume(output_shape), dtype=np.float32)

print(f"[INFO] Expect input shape: {input_shape}, output shape: {output_shape}")

# ====== ZeroMQ server ======
context_zmq = zmq.Context()
socket = context_zmq.socket(zmq.REP)
socket.bind("tcp://*:5555")

print("[INFO] TensorRT service is running at tcp://*:5555 ...")

while True:
    message = socket.recv()
    print(f"[INFO] Received message: {len(message)} bytes")

    # Normally you would parse message -> preprocess -> copy to GPU -> run inference
    # For now, just send a dummy response
    socket.send(b"OK")

