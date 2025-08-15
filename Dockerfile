# Base image cho Jetson Nano (JetPack 4.6.1)
FROM nvcr.io/nvidia/l4t-base:r32.7.1

# Cài Python3 và các thư viện hệ thống cần thiết
RUN apt-get update && apt-get install -y \
    python3 python3-pip python3-dev \
    libglib2.0-dev libsm6 libxext6 libxrender-dev wget \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

# Nâng cấp pip (phiên bản mới nhất hỗ trợ Python 3.6)
RUN python3 -m pip install --upgrade pip==21.3.1 setuptools==59.6.0

# Copy requirements.txt vào container
COPY requirements.txt /tmp/

# Cài Python packages trong requirements.txt (không cài torch & torchvision ở đây)
RUN pip3 install --no-cache-dir -r /tmp/requirements.txt \
    --find-links https://download.pytorch.org/whl/torch_stable.html

# Tải và cài torch và torchvision bản cho Jetson Nano
RUN wget https://developer.download.nvidia.com/compute/redist/jp/v46/pytorch/torch-1.10.0-cp36-cp36m-linux_aarch64.whl && \
    wget https://developer.download.nvidia.com/compute/redist/jp/v46/pytorch/torchvision-0.11.1-cp36-cp36m-linux_aarch64.whl && \
    pip3 install torch-1.10.0-cp36-cp36m-linux_aarch64.whl torchvision-0.11.1-cp36-cp36m-linux_aarch64.whl && \
    rm -f torch-1.10.0-cp36-cp36m-linux_aarch64.whl torchvision-0.11.1-cp36-cp36m-linux_aarch64.whl

# Tải và cài tensorRT và pycuda bản cho Jetson Nano
RUN apt-get update && apt-get install -y \
    python3-pycuda \
    libnvinfer-bin \
    libnvinfer-dev \
    libnvinfer-plugin-dev \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

RUN apt-get update && apt-get install -y \
    libgstreamer1.0-dev \
    libgstreamer-plugins-base1.0-dev \
    libgstreamer-plugins-good1.0-dev
    
# Thiết lập thư mục làm việc và copy source code vào container
WORKDIR /workspace/project
COPY . .

# Đặt biến môi trường UTF-8 để tránh lỗi encoding
ENV PYTHONIOENCODING=utf-8

# Lệnh mặc định khi chạy container
CMD ["python3", "main.py"]

