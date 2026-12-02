import sys, os, json, cv2, torch, numpy as np
from pathlib import Path

sys.path.insert(0, r"C:\Users\Admin\Documents\Module4_AIReturn")
from v3 import ReferencePipelineV3

def compute_iou_iog_dist(box1, box2):
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2
    xa, ya = max(x1, x2), max(y1, y2)
    xb, yb = min(x1 + w1, x2 + w2), min(y1 + h1, y2 + h2)
    inter = max(0, xb - xa) * max(0, yb - ya)
    u = w1 * h1 + w2 * h2 - inter
    iou = inter / u if u > 0 else 0.0
    iog = inter / (w1 * h1) if (w1 * h1) > 0 else 0.0
    cx1, cy1 = x1 + w1 / 2.0, y1 + h1 / 2.0
    cx2, cy2 = x2 + w2 / 2.0, y2 + h2 / 2.0
    dist = np.sqrt((cx1 - cx2)**2 + (cy1 - cy2)**2)
    return float(iou), float(iog), float(dist)

def run_crack_simulation():
    p = ReferencePipelineV3()

    # 1. Load 4 Crack GTs
    with open(r"C:\Users\Admin\Documents\Module4_AIReturn\eval_results\v3_b_proposal_recall_summary.json", "r", encoding="utf-8") as f:
        v3_b_sum = json.load(f)
    crack_gts = [c for c in v3_b_sum["defect_cases"] if c["type"] == "crack"]

    # 2. Load 38 Artwork FP candidates
    with open(r"C:\Users\Admin\Documents\Module4_AIReturn\eval_results\audit_109_false_positives_detailed.json", "r", encoding="utf-8") as f:
        fp_data = json.load(f)
    artwork_fps = [c for c in fp_data["detailed_candidate_records"] if c["cause_group"] == "GROUP_3_PAINTED_ARTWORK_MISALIGNMENT"]

    print(f"Loaded {len(crack_gts)} Crack GTs and {len(artwork_fps)} Artwork FPs.")

    # Pre-cache image pairs
    image_cache = {}
    prof_id_map = {
        "intact_01_B1_front": "B1_01_front",
        "intact_02_B1_back": "B1_02_back",
        "intact_05_B5_front": "B5_01_front",
        "intact_09_B14_front": "B14_01_front",
        "intact_17_B22_front": "B22_01_front",
        "B1_01_front": "B1_01_front",
        "B1_02_back": "B1_02_back",
        "B5_01_front": "B5_01_front",
        "B10_01_front": "B10_01_front"
    }

    def get_context(img_id, is_gt=False):
        if img_id in image_cache:
            return image_cache[img_id]
        prof_id = prof_id_map.get(img_id, img_id)
        prof_p = f"C:\\Users\\Admin\\Documents\\Module4_AIReturn\\data\\profiles\\{prof_id}_profile.pt"
        if is_gt:
            img_p = f"E:\\Ceramic_Defect_Benchmark\\D1_Standard\\{img_id}_crack_00.png"
            if not os.path.exists(img_p):
                img_p = f"E:\\Ceramic_Defect_Benchmark\\D1_Standard\\{img_id}_crack_01.png"
        else:
            img_p = f"C:\\Users\\Admin\\Documents\\Module4_AIReturn\\data\\intact_30_benchmark\\{img_id}.png"


        norm_res = p.base_pipeline.normalizer.normalize(img_p)
        prof = p.load_profile(prof_p)
        ref_w, ref_m_w, common_m, _ = p.base_pipeline.aligner.align(prof["reference_bgr"], prof["fg_mask"], norm_res[0], norm_res[1])
        ctx = {
            "ret_c": norm_res[0], "ret_m": norm_res[1], "ref_w": ref_w, "ref_m_w": ref_m_w, "common_m": common_m,
            "transform_meta": norm_res[2]
        }
        image_cache[img_id] = ctx
        return ctx

    # Match Crack GTs to get their bounding box on canvas
    gt_eval_data = []
    for gt in crack_gts:
        cid = gt["id"]
        parts = cid.split("_")
        img_id = f"{parts[0]}_{parts[1]}_{parts[2]}"
        ctx = get_context(img_id, is_gt=True)
        # Find matched proposal
        rep = p.inspect_return(
            f"E:\\Ceramic_Defect_Benchmark\\D1_Standard\\{cid}.png",
            f"C:\\Users\\Admin\\Documents\\Module4_AIReturn\\data\\profiles\\{img_id}_profile.pt"
        )
        all_cands = rep["confirmed_defects"] + rep["needs_human_review_items"] + rep["normal_candidates"]
        best_c = None
        best_iou = -1.0
        for cand in all_cands:
            iou, iog, dist = compute_iou_iog_dist(gt["gt_bbox"], cand["bbox_raw"])
            if iou > best_iou:
                best_iou = iou
                best_c = cand
        gt_eval_data.append({
            "id": cid,
            "img_id": img_id,
            "bbox_canvas": best_c["bbox_canvas"],
            "bbox_raw": best_c["bbox_raw"],
            "cand_id": best_c["candidate_id"],
            "gt_bbox": gt["gt_bbox"],
            "iou": best_iou,
            "is_gt": True,
            "orig_crack_score": best_c["expert_evidence"]["CRACK"]["score"]
        })

    all_subjects = []
    for g in gt_eval_data:
        all_subjects.append(g)
    for a in artwork_fps:
        all_subjects.append({
            "id": a["candidate_id"],
            "img_id": a["image_id"],
            "bbox_canvas": a["bbox_canvas"],
            "bbox_raw": a["bbox_raw"],
            "cand_id": a["candidate_id"],
            "is_gt": False,
            "orig_crack_score": a.get("scores", {}).get("crack", 0.0)
        })

    # Test sensitivity across skeleton mask thresholds: tau_mask in [15, 25, 40]
    tau_masks = [15.0, 25.0, 40.0]
    tau_medians = [120.0, 130.0, 135.0, 140.0]

    results = []
    for subj in all_subjects:
        ctx = get_context(subj["img_id"], is_gt=subj["is_gt"])
        bx, by, bw, bh = subj["bbox_canvas"]
        roi_ret_lab = cv2.cvtColor(ctx["ret_c"][by:by+bh, bx:bx+bw], cv2.COLOR_BGR2LAB).astype(np.float32)
        roi_ref_lab = cv2.cvtColor(ctx["ref_w"][by:by+bh, bx:bx+bw], cv2.COLOR_BGR2LAB).astype(np.float32)
        roi_cm = ctx["common_m"][by:by+bh, bx:bx+bw]

        roi_dep = np.maximum(0.0, roi_ref_lab[:, :, 0] - roi_ret_lab[:, :, 0])
        roi_dep[roi_cm == 0] = 0.0

        valid_dep = roi_dep[roi_cm > 0]
        max_dep = float(np.max(valid_dep)) if len(valid_dep) > 0 else 0.0
        p90_dep = float(np.percentile(valid_dep, 90)) if len(valid_dep) > 0 else 0.0

        mask_metrics = {}
        for tm in tau_masks:
            groove_bin = (roi_dep >= tm).astype(np.uint8) * 255
            if np.sum(groove_bin > 0) >= 3:
                skel = cv2.ximgproc.thinning(groove_bin, thinningType=cv2.ximgproc.THINNING_ZHANGSUEN)
            else:
                skel = np.zeros_like(groove_bin)

            skel_pts = np.where(skel > 0)
            n_skel = len(skel_pts[0])
            if n_skel > 0:
                vals = roi_dep[skel_pts]
                mean_s = float(np.mean(vals))
                med_s = float(np.median(vals))
            else:
                mean_s = 0.0
                med_s = 0.0

            # Compute phi_median for various tau_median
            phi_vals = {}
            for tmed in tau_medians:
                phi_vals[f"phi_{int(tmed)}"] = round(1.0 / (1.0 + np.exp(-(med_s - tmed) / 15.0)), 4)

            mask_metrics[f"tau_mask_{int(tm)}"] = {
                "skel_len": n_skel,
                "mean_skel": round(mean_s, 2),
                "median_skel": round(med_s, 2),
                "phi_values": phi_vals
            }

        results.append({
            "id": subj["id"],
            "cand_id": subj["cand_id"],
            "img_id": subj["img_id"],
            "is_gt": subj["is_gt"],
            "orig_crack_score": subj["orig_crack_score"],
            "max_dep": round(max_dep, 2),
            "p90_dep": round(p90_dep, 2),
            "masks": mask_metrics
        })

    with open(r"C:\Users\Admin\Documents\Module4_AIReturn\eval_results\crack_median_skeleton_simulation.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 90)
    print("SIMULATION RESULTS: 4 CRACK GTs")
    print("=" * 90)
    gt_res = [r for r in results if r["is_gt"]]
    for r in gt_res:
        print(f"[{r['id']}] Orig Crack Score: {r['orig_crack_score']:.4f} | Max dL: {r['max_dep']:.1f} | P90 dL: {r['p90_dep']:.1f}")
        for tm in [15, 25, 40]:
            m = r["masks"][f"tau_mask_{tm}"]
            phis = m["phi_values"]
            print(f"  Mask tau={tm:2d}px: Skel={m['skel_len']:3d} | Mean={m['mean_skel']:5.1f} | Median={m['median_skel']:5.1f} | Phi120={phis['phi_120']:.3f} | Phi130={phis['phi_130']:.3f} | Phi135={phis['phi_135']:.3f} | Phi140={phis['phi_140']:.3f}")

    print("\n" + "=" * 90)
    print("SIMULATION RESULTS: 38 ARTWORK FPs (SUMMARY DISTRIBUTIONS)")
    print("=" * 90)
    art_res = [r for r in results if not r["is_gt"]]
    for tm in [15, 25, 40]:
        meds = [r["masks"][f"tau_mask_{tm}"]["median_skel"] for r in art_res]
        means = [r["masks"][f"tau_mask_{tm}"]["mean_skel"] for r in art_res]
        p120 = [r["masks"][f"tau_mask_{tm}"]["phi_values"]["phi_120"] for r in art_res]
        p130 = [r["masks"][f"tau_mask_{tm}"]["phi_values"]["phi_130"] for r in art_res]
        p135 = [r["masks"][f"tau_mask_{tm}"]["phi_values"]["phi_135"] for r in art_res]
        p140 = [r["masks"][f"tau_mask_{tm}"]["phi_values"]["phi_140"] for r in art_res]
        print(f"--- SKELETON MASK THRESHOLD tau_mask = {tm} ---")
        print(f"  Mean of Mean Skel:   {np.mean(means):.1f} (min={min(means):.1f}, max={max(means):.1f})")
        print(f"  Mean of Median Skel: {np.mean(meds):.1f} (min={min(meds):.1f}, max={max(meds):.1f})")
        print(f"  Phi_120: Mean={np.mean(p120):.4f}, Max={max(p120):.4f}, Count >= 0.50: {sum(1 for x in p120 if x>=0.50)}/38")
        print(f"  Phi_130: Mean={np.mean(p130):.4f}, Max={max(p130):.4f}, Count >= 0.50: {sum(1 for x in p130 if x>=0.50)}/38")
        print(f"  Phi_135: Mean={np.mean(p135):.4f}, Max={max(p135):.4f}, Count >= 0.50: {sum(1 for x in p135 if x>=0.50)}/38")
        print(f"  Phi_140: Mean={np.mean(p140):.4f}, Max={max(p140):.4f}, Count >= 0.50: {sum(1 for x in p140 if x>=0.50)}/38")

    print("\n" + "=" * 90)
    print("DETAILED ARTWORK CANDIDATES: HIGHEST MEDIAN SKELETON SAMPLES")
    print("=" * 90)
    # Sort artwork by median_skel (tau_mask=25) descending
    art_sorted = sorted(art_res, key=lambda r: r["masks"]["tau_mask_25"]["median_skel"], reverse=True)
    for r in art_sorted[:8]:
        m25 = r["masks"]["tau_mask_25"]
        print(f"  {r['img_id']:22s} {r['cand_id']:9s} | Max dL={r['max_dep']:5.1f} | Mean Skel={m25['mean_skel']:5.1f} | Median Skel={m25['median_skel']:5.1f} | Phi130={m25['phi_values']['phi_130']:.3f} | Phi135={m25['phi_values']['phi_135']:.3f}")

if __name__ == "__main__":
    run_crack_simulation()
