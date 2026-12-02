"""
In danh sách phát hiện chuẩn của AI
"""

import os
import sys

sys.path.insert(0, os.path.abspath("."))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from core.pipeline import ReferencePipeline

pipeline = ReferencePipeline(profiles_dir="data/profiles")
img_path = "training/experiments/B10_rich_photorealistic_defects.png"
product_id = "B10_01_front"
output_dir = "training/experiments/ai_inspection_results"

res = pipeline.inspect_return(
    return_img_path=img_path,
    product_id=product_id,
    output_dir=output_dir
)

print("\n" + "="*60)
print(f"KẾT QUẢ AI PHÁT HIỆN: {len(res.get('defects', []))} KHUYẾT TẬT")
print("="*60)
for idx, d in enumerate(res.get('defects', []), 1):
    bbox = d.get('bbox', [0, 0, 0, 0])
    cat = d.get('category', 'defect')
    label = d.get('label', 'Khuyết tật')
    print(f" {idx:2d}. [{cat.upper()}] {label} - Tọa độ: x={bbox[0]}, y={bbox[1]}, w={bbox[2]}, h={bbox[3]}")
