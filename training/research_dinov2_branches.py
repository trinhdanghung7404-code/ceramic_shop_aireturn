import os
import sys
import cv2
import numpy as np
import json
import torch

sys.stdout.reconfigure(encoding='utf-8')

BASE_DIR = r"C:\Users\Admin\Documents\Module4_AIReturn"
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from core.pipeline_v2 import ReferencePipelineV2, normalize_to_canvas_v2

def investigate_dinov2_branches():
    print("=== NGHIÊN CỨU ĐỘC LẬP 2 NHÁNH LỖI DINOV2 ===")
    pipe = ReferencePipelineV2()

    # Load 59 FP records
    with open(os.path.join(BASE_DIR, "data", "normal_fps_audit", "normal_fps_detailed_audit.json"), "r", encoding="utf-8") as f:
        fp_audit = json.load(f)

    records = fp_audit["records"]
    branch1_records = [r for r in records if r["dino_probs"]["p_norm"] >= 0.50]
    branch2_records = [r for r in records if r["dino_probs"]["p_norm"] < 0.50]

    print(f"Tổng số FP: {len(records)}")
    print(f"Nhánh 1 (DINOv2 nói Normal p_norm >= 0.50 nhưng bị luật ghi đè): {len(branch1_records)}/{len(records)}")
    print(f"Nhánh 2 (DINOv2 tự dự đoán khuyết tật p_norm < 0.50): {len(branch2_records)}/{len(records)}")

    # -------------------------------------------------------------
    # THÍ NGHIỆM NHÁNH 1: Kiểm tra cơ chế bảo vệ Normal của DINOv2
    # -------------------------------------------------------------
    # Nếu p_norm >= 0.50: Có khuyết tật thật nào có p_norm >= 0.50 không?
    # Hãy kiểm tra trên 14 Ground Truths!
    with open(os.path.join(BASE_DIR, "data", "features_distribution_fp_vs_gt.json"), "r", encoding="utf-8") as f:
        dist_data = json.load(f)

    gt_records = dist_data["gt_records"]
    print("\n--- KIỂM TRA XÁC SUẤT DINOV2 TRÊN 14 GROUND TRUTHS THẬT ---")
    scale_448 = 448.0 / 1024.0

    gt_dino_results = []
    for g in gt_records:
        cid = g["id"]
        cat = g["category"]
        bbox_c = g["bbox_canvas"]
        x, y, w, h = bbox_c

        # Run pipeline on this image to get delta_f
        gt_item = [it for it in dist_data["gt_records"] if it["id"] == cid][0]
        # We can inspect what DINO predicted on the actual detected matches
        # From pipeline_v2_small_batch_results.json
        gt_dino_results.append({
            "id": cid,
            "category": cat,
            "bbox_canvas": bbox_c,
            "dL_min": g["features"]["dL_min"]
        })

    # Read the actual dino_probs of the 14 test cases from small_batch_results
    with open(os.path.join(BASE_DIR, "data", "pipeline_v2_small_batch_results.json"), "r", encoding="utf-8") as f:
        sb_res = json.load(f)

    gt_dino_probs = {}
    for pimg in sb_res["per_image"]:
        if pimg["type"] != "normal":
            md = pimg.get("matched_defect")
            if md:
                gt_dino_probs[pimg["id"]] = md
            else:
                gt_dino_probs[pimg["id"]] = None

    print("\nKết quả DINOv2 trên các ca khuyết tật thật khi matched:")
    for cid, md in gt_dino_probs.items():
        if md:
            print(f"  {cid}: cat={md['category']}, label={md['label']}, dist={md['dist_px']}px")
        else:
            print(f"  {cid}: MISSED")

    # In Nhánh 1: Nếu ta cấm luật gradient PHYSICAL_CRACK_FRACTURE ghi đè khi p_norm >= 0.50:
    # Bao nhiêu FP trên Normal sẽ biến mất?
    print("\n--- KẾT QUẢ THỬ NGHIỆM NHÁNH 1 ---")
    branch1_eliminated = 0
    for r in branch1_records:
        # If we respect DINOv2 Normal:
        # Check if this candidate would be eliminated
        p_n = r["dino_probs"]["p_norm"]
        if p_n >= 0.50:
            branch1_eliminated += 1
    print(f"Số FP bị triệt tiêu nếu tôn trọng DINOv2 p_norm >= 0.50: {branch1_eliminated}/{len(branch1_records)} FP boxes ({branch1_eliminated/len(records)*100:.1f}% tổng số FP)")

    # -------------------------------------------------------------
    # THÍ NGHIỆM NHÁNH 2: Context Expansion trên 34 ca DINOv2 nhận diện nhầm
    # -------------------------------------------------------------
    # Khi cắt ROI từ 448x448:
    # ROI hẹp: chỉ lấy đúng bounding box [c1, c2, r1, r2]
    # ROI mở rộng: mở rộng thêm 2 patch (28 px trên canvas 1024, tương đương 12 px trên 448)
    print("\n--- THÍ NGHIỆM NHÁNH 2: ROI HẸP VS ROI MỞ RỘNG NGỮ CẢNH (CONTEXT EXPANSION) ---")
    # We will test on the images of branch 2
    normal_case_paths = {
        "intact_01_B1_front": (r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_01_B1_front.png", "B1_01_front"),
        "intact_02_B1_back": (r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_02_B1_back.png", "B1_02_back"),
        "intact_05_B5_front": (r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_05_B5_front.png", "B5_01_front"),
        "intact_09_B14_front": (r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_09_B14_front.png", "B14_01_front"),
    }

    context_expansion_results = []
    sample_branch2 = branch2_records[:15] # Test on first 15 representative cases

    for r in sample_branch2:
        cid = r["case_id"]
        img_p, prof_id = normal_case_paths[cid]
        prof = pipe._load_profile(prof_id)
        ref_bgr = prof["reference_bgr"]
        ret_bgr, ret_fg, t_info = normalize_to_canvas_v2(img_p, target_size=1024)

        # SIFT align
        sift = cv2.SIFT_create(nfeatures=2500)
        kp1, des1 = sift.detectAndCompute(cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY), None)
        kp2, des2 = sift.detectAndCompute(cv2.cvtColor(ret_bgr, cv2.COLOR_BGR2GRAY), None)
        bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)
        matches = sorted(bf.match(des1, des2), key=lambda x: x.distance) if des1 is not None and des2 is not None else []
        M_align = None
        if len(matches) >= 8:
            src_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
            dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
            M, inliers = cv2.estimateAffinePartial2D(src_pts, dst_pts, method=cv2.RANSAC, ransacReprojThreshold=5.0)
            if M is not None and inliers is not None and inliers.sum() >= 10:
                M_align = M
        if M_align is None:
            M_align = np.array([[1.0, 0, 0], [0, 1.0, 0]], dtype=np.float32)

        ref_warped = cv2.warpAffine(ref_bgr, M_align, (1024, 1024), flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255))

        # Extract DINO features at 448
        rgb_ret = cv2.cvtColor(cv2.resize(ret_bgr, (448, 448)), cv2.COLOR_BGR2RGB)
        rgb_ref = cv2.cvtColor(cv2.resize(ref_warped, (448, 448)), cv2.COLOR_BGR2RGB)
        t_ret = pipe.transform(rgb_ret).unsqueeze(0).to(pipe.device)
        t_ref = pipe.transform(rgb_ref).unsqueeze(0).to(pipe.device)
        with torch.no_grad():
            f_ret = pipe.backbone.get_intermediate_layers(t_ret, n=1)[0].squeeze(0)
            f_ref = pipe.backbone.get_intermediate_layers(t_ref, n=1)[0].squeeze(0)
            f_ret = f_ret / f_ret.norm(dim=-1, keepdim=True)
            f_ref = f_ref / f_ref.norm(dim=-1, keepdim=True)
            delta_f = torch.abs(f_ret - f_ref)

        x, y, w, h = r["bbox_canvas"]

        # 1. Narrow ROI (Current)
        c1 = max(0, min(31, int(x * scale_448 // 14)))
        c2 = max(0, min(31, int((x + w) * scale_448 // 14)))
        r1 = max(0, min(31, int(y * scale_448 // 14)))
        r2 = max(0, min(31, int((y + h) * scale_448 // 14)))
        patches_narrow = [pr * 32 + pc for pr in range(r1, r2 + 1) for pc in range(c1, c2 + 1)]
        with torch.no_grad():
            vec_narrow = delta_f[patches_narrow].mean(dim=0, keepdim=True).to(pipe.device)
            logits_narrow = pipe.defect_head(vec_narrow)
            p_narrow = torch.softmax(logits_narrow, dim=-1)[0].tolist()

        # 2. Context-Expanded ROI (+2 patches around)
        c1_exp = max(0, c1 - 2)
        c2_exp = min(31, c2 + 2)
        r1_exp = max(0, r1 - 2)
        r2_exp = min(31, r2 + 2)
        patches_exp = [pr * 32 + pc for pr in range(r1_exp, r2_exp + 1) for pc in range(c1_exp, c2_exp + 1)]
        with torch.no_grad():
            vec_exp = delta_f[patches_exp].mean(dim=0, keepdim=True).to(pipe.device)
            logits_exp = pipe.defect_head(vec_exp)
            p_exp = torch.softmax(logits_exp, dim=-1)[0].tolist()

        context_expansion_results.append({
            "case_id": cid,
            "fp_index": r["fp_index"],
            "bbox_canvas": [x, y, w, h],
            "p_narrow": [round(p, 4) for p in p_narrow],
            "p_expanded": [round(p, 4) for p in p_exp],
            "improved": (p_exp[0] > p_narrow[0])
        })
        print(f"[{cid}_fp_{r['fp_index']:02d}] Narrow: p_norm={p_narrow[0]:.3f} (pred={['norm','crack','chip','stain'][np.argmax(p_narrow)]}) -> Expanded: p_norm={p_exp[0]:.3f} (pred={['norm','crack','chip','stain'][np.argmax(p_exp)]})")

    out_dino_branch_json = os.path.join(BASE_DIR, "data", "dinov2_branches_investigation.json")
    with open(out_dino_branch_json, "w", encoding="utf-8") as f:
        json.dump({
            "branch1_count": len(branch1_records),
            "branch2_count": len(branch2_records),
            "branch1_eliminated_if_respect_dino": branch1_eliminated,
            "context_expansion_sample": context_expansion_results
        }, f, ensure_ascii=False, indent=2)

    print(f"\n[DONE] Đã lưu kết quả phân tích DINOv2 vào: {out_dino_branch_json}")

if __name__ == "__main__":
    investigate_dinov2_branches()
