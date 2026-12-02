#!/usr/bin/env bash
# ==============================================================================
# setup_ubuntu.sh - Tự động cài đặt môi trường trên Ubuntu Server (20.04 / 22.04 / 24.04)
# ==============================================================================

set -e

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"

echo "======================================================================"
echo " [1/4] Cập nhật hệ điều hành và cài đặt gói hệ thống (OpenCV / System Libs)"
echo "======================================================================"
sudo apt update
sudo apt install -y python3 python3-pip python3-venv libgl1 libglib2.0-0 curl wget git

# Tùy chọn cài đặt Cloudflared chính thức cho Ubuntu (để có URL HTTPS cho Safari di động)
if ! command -v cloudflared &> /dev/null; then
    echo ">> Đang cài đặt Cloudflared chính thức cho Ubuntu..."
    curl -fsSL https://pkg.cloudflare.com/cloudflare-main.gpg | sudo tee /usr/share/keyrings/cloudflare-main.gpg >/dev/null
    echo 'deb [signed-by=/usr/share/keyrings/cloudflare-main.gpg] https://pkg.cloudflare.com/cloudflared jammy main' | sudo tee /etc/apt/sources.list.d/cloudflared.list
    sudo apt update && sudo apt install -y cloudflared || echo "[WARN] Không cài được cloudflared qua apt, sẽ dùng chế độ local/LAN IP."
fi

echo "======================================================================"
echo " [2/4] Khởi tạo Python Virtual Environment (venv)"
echo "======================================================================"
if [ ! -d "venv" ]; then
    python3 -m venv venv
    echo ">> Đã tạo môi trường venv thành công."
fi

source venv/bin/activate
pip install --upgrade pip setuptools wheel

echo "======================================================================"
echo " [3/4] Cài đặt các thư viện Python (PyTorch CPU, DINOv2, OpenCV, FastAPI)"
echo "======================================================================"
# Cài đặt PyTorch bản thuần CPU để tiết kiệm dung lượng ổ cứng (nếu máy chủ không có GPU)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Cài đặt các gói còn lại từ requirements.txt
pip install -r requirements.txt

echo "======================================================================"
echo " [4/4] Khởi tạo các thư mục dữ liệu và phân quyền"
echo "======================================================================"
mkdir -p data/profiles data/references data/ghost_overlays uploads models
chmod +x run_server.sh

echo "======================================================================"
echo "   HOÀN TẤT THIẾT LẬP MÔI TRƯỜNG TRÊN UBUNTU SERVER!"
echo "   Để khởi động server, chạy:"
echo "       ./run_server.sh"
echo "======================================================================"
