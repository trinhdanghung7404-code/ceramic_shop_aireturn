FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    TORCH_HOME=/app/cache/torch

WORKDIR /app

# Cài đặt các thư viện hệ thống cần thiết cho OpenCV và mạng
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Cài đặt PyTorch CPU và các gói phụ thuộc
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

# Sao chép toàn bộ mã nguồn và dữ liệu
COPY . .

# Tạo sẵn thư mục lưu trữ
RUN mkdir -p data/profiles data/references data/ghost_overlays uploads models /app/cache/torch

EXPOSE 8000

CMD ["python", "app.py"]
