import os
import sys

BASE_DIR = r"C:\Users\Admin\Documents\Module4_AIReturn"
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from core.pipeline import ReferencePipeline

def main():
    print("=" * 80)
    print("KIỂM THỬ ĐỘC LẬP BƯỚC 1: CD-MLP GATING & SỢI CHỈ ĐỎ")
    print("=" * 80)
    
    pipe = ReferencePipeline()

    # 1. Kiểm tra ca Sợi chỉ đỏ (uploads/66379f44)
    thread_img = os.path.join(BASE_DIR, "uploads", "66379f44", "customer_front_processed.png")
    print(f"\n[TEST 1] Đang kiểm tra ca Sợi chỉ đỏ: {thread_img}")
    if os.path.exists(thread_img):
        res_thread = pipe.inspect_return(thread_img, "B22_01_front", ablation_mode="B")
        is_dam = res_thread.get("is_damaged", False)
        defects = res_thread.get("defects", [])
        print(f" -> Kết quả is_damaged: {is_dam}")
        print(f" -> Số lượng khuyết tật phát hiện: {len(defects)}")
        for i, d in enumerate(defects, 1):
            print(f"    Khuyết tật #{i}: Category={d.get('category')} | Label={d.get('label')} | BBox={d.get('bbox')} | Area={d.get('area_pixels')}")
    else:
        print(f" -> LỖI: Không tìm thấy ảnh {thread_img}")

    # 2. Kiểm tra Regression trên ảnh Intact B22
    intact_img = os.path.join(BASE_DIR, "data", "benchmark_scenarios", "INTACT_B22_01_front.png")
    if not os.path.exists(intact_img):
        intact_img = os.path.join(BASE_DIR, "data", "intact_30_benchmark", "intact_17_B22_front.png")
    
    print(f"\n[TEST 2] Đang kiểm tra Regression bình lành (Intact): {intact_img}")
    if os.path.exists(intact_img):
        res_intact = pipe.inspect_return(intact_img, "B22_01_front", ablation_mode="B")
        is_dam_intact = res_intact.get("is_damaged", False)
        defects_intact = res_intact.get("defects", [])
        print(f" -> Báo động giả (is_damaged): {is_dam_intact} (Kỳ vọng: False)")
        print(f" -> Số lượng khuyết tật: {len(defects_intact)} (Kỳ vọng: 0)")
        if defects_intact:
            for d in defects_intact:
                print(f"    [CẢNH BÁO FP]: {d}")
    else:
        print(f" -> LỖI: Không tìm thấy ảnh Intact tại cả 2 đường dẫn.")

    print("\n" + "=" * 80)
    print("HOÀN THÀNH KIỂM THỬ BƯỚC 1")
    print("=" * 80)

if __name__ == "__main__":
    main()
