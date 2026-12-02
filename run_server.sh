#!/usr/bin/env bash
# ==============================================================================
# run_server.sh - Khởi động AI Return Inspection Server trên Ubuntu Linux
# ==============================================================================

set -e

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"

# 1. Tìm Python Virtual Environment
if [ -d "$DIR/venv" ]; then
    PYTHON_BIN="$DIR/venv/bin/python3"
elif [ -d "$DIR/.venv" ]; then
    PYTHON_BIN="$DIR/.venv/bin/python3"
else
    PYTHON_BIN="$(which python3)"
fi

echo "======================================================================"
echo "   KHỞI ĐỘNG AI CAPTURE SERVER (MODULE 4 RETURN INSPECTION)"
echo "   Python: $PYTHON_BIN"
echo "   Working Dir: $DIR"
echo "======================================================================"

# 2. Đảm bảo các thư mục bắt buộc tồn tại
mkdir -p data/profiles data/references data/ghost_overlays uploads models

# 3. Khởi chạy server FastAPI
exec "$PYTHON_BIN" app.py
