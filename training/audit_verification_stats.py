import sys, json, torch, cv2, numpy as np
sys.path.insert(0, r"C:\Users\Admin\Documents\Module4_AIReturn")

from v3 import ReferencePipelineV3B

def audit_stats():
    # -------------------------------------------------------------
    # TASK 3: Đối soát số liệu 14 Defect GTs từ JSON gốc
    # -------------------------------------------------------------
    json_path = r"C:\Users\Admin\Documents\Module4_AIReturn\eval_results\v3_b_proposal_recall_summary.json"
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    defect_cases = data["defect_cases"]
    n_total = len(defect_cases)

    ious = [c["best_primary_iou"] for c in defect_cases]
    dists = [c["best_primary_dist"] for c in defect_cases]
    iogs = [c["best_primary_iog"] for c in defect_cases]

    print("=" * 80)
    print("TASK 3: ĐỐI SOÁT SỐ LIỆU CHÍNH XÁC TỪ JSON GỐC (14 DEFECT GTs)")
    print("=" * 80)
    print(f"Tổng số mẫu đưa vào thống kê: {n_total} / 14")
    print(f"1. IoU trung bình toàn bộ 14 mẫu:      {np.mean(ious):.4f} (Min: {min(ious):.3f}, Max: {max(ious):.3f})")
    print(f"2. Sai lệch tâm trung bình 14 mẫu:     {np.mean(dists):.2f} px (Min: {min(dists):.1f}px, Max: {max(dists):.1f}px)")
    print(f"3. IoG (Độ phủ) trung bình 14 mẫu:     {np.mean(iogs):.4f}")

    # Breakdown by defect type
    types = ["crack", "chip", "stain"]
    print("\nPhân rã theo loại khuyết tật:")
    for t in types:
        sub = [c for c in defect_cases if c["type"] == t]
        sub_ious = [c["best_primary_iou"] for c in sub]
        sub_dists = [c["best_primary_dist"] for c in sub]
        print(f" - {t.upper():5s} ({len(sub)} mẫu): IoU TB = {np.mean(sub_ious):.4f} | Dist TB = {np.mean(sub_dists):.2f} px")

    # -------------------------------------------------------------
    # TASK 4: Thống kê 60 Primary candidates trên 5 ảnh Normal
    # -------------------------------------------------------------
    print("\n" + "=" * 80)
    print("TASK 4: THỐNG KÊ CHI TIẾT PRIMARY CANDIDATES TRÊN 5 ẢNH NORMAL")
    print("=" * 80)

    p = ReferencePipelineV3B()
    normal_cases = [
        {"id": "intact_01_B1_front", "prof_id": "B1_01_front", "path": r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_01_B1_front.png"},
        {"id": "intact_02_B1_back", "prof_id": "B1_02_back", "path": r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_02_B1_back.png"},
        {"id": "intact_05_B5_front", "prof_id": "B5_01_front", "path": r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_05_B5_front.png"},
        {"id": "intact_09_B14_front", "prof_id": "B14_01_front", "path": r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_09_B14_front.png"},
        {"id": "intact_17_B22_front", "prof_id": "B22_01_front", "path": r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_17_B22_front.png"}
    ]

    for nc in normal_cases:
        prof_path = f"C:\\Users\\Admin\\Documents\\Module4_AIReturn\\data\\profiles\\{nc['prof_id']}_profile.pt"
        res = p.inspect_return(nc["path"], prof_path)
        pri = res["proposals"]["primary_proposals"]

        areas = [c["area_px"] for c in pri]
        energies = [c["A_total"] for c in pri]
        t1_cnt = sum(1 for c in pri if c.get("tier") == "TIER_1")
        t2_cnt = sum(1 for c in pri if c.get("tier") == "TIER_2")

        print(f"\n--- {nc['id']} (Primary Count: {len(pri)} | T1: {t1_cnt}, T2: {t2_cnt}) ---")
        print(f"  Diện tích (px):    Mean={np.mean(areas):.1f} | Med={np.median(areas):.1f} | Min={min(areas)} | Max={max(areas)}")
        print(f"  Năng lượng A_tot:  Mean={np.mean(energies):.2f} | Med={np.median(energies):.2f} | Min={min(energies):.2f} | Max={max(energies):.2f}")
        print(f"  Phân bố diện tích: <10px: {sum(1 for a in areas if a<10)}, 10-50px: {sum(1 for a in areas if 10<=a<50)}, >50px: {sum(1 for a in areas if a>=50)}")
        print(f"  Phân bố năng lượng: <1.5: {sum(1 for e in energies if e<1.5)}, 1.5-3.0: {sum(1 for e in energies if 1.5<=e<3.0)}, >3.0: {sum(1 for e in energies if e>=3.0)}")

if __name__ == "__main__":
    audit_stats()
