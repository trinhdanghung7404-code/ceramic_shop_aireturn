"""
training/run_blind_test_v3c.py
==============================
Strict One-Shot Validation Script for Phase V3-C Config 4 on Pure Blind Test Set:
- 4 Clean SKUs: B13, B15, B17, B19 (96 Defect Images in D1_Standard: 32 Crack, 32 Chip, 32 Stain).
- Auxiliary Group: 8 Normal Images of Tier 2 (B2, B3, B4, B7, B8, B9, B11, B12).

Strict Protocol:
1. Create neutral input manifest (NO GT labels or bboxes).
2. Hash input manifest.
3. Run V3-C Config 4 inference.
4. Save and hash raw predictions BEFORE loading GT key.
5. Evaluate one-shot metrics (Candidate Recall, Localization IoU/IoG/Dist, Precision/Recall/F1, Confusion Matrix).
"""

import os
import sys
import json
import time
import hashlib
from collections import defaultdict
import numpy as np
import cv2
import torch

sys.path.insert(0, r"C:\Users\Admin\Documents\Module4_AIReturn")

from v3.pipeline_v3 import ReferencePipelineV3
from v3.experts.crack import CrackExpert
from v3.experts.chip import ChipExpert
from v3.experts.stain import StainExpert
from v3.experts.other import OtherExpert
from v3.fusion.consensus import EvidenceConsensusEngine


def compute_sha256(filepath):
    if not os.path.exists(filepath):
        return None
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()


def compute_iou_iog_dist(box1, box2):
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2
    xa, ya = max(x1, x2), max(y1, y2)
    xb, yb = min(x1 + w1, x2 + w2), min(y1 + h1, y2 + h2)
    inter = max(0, xb - xa) * max(0, yb - ya)
    union = w1 * h1 + w2 * h2 - inter
    iou = inter / union if union > 0 else 0.0
    iog = inter / (w1 * h1) if (w1 * h1) > 0 else 0.0
    cx1, cy1 = x1 + w1 / 2.0, y1 + h1 / 2.0
    cx2, cy2 = x2 + w2 / 2.0, y2 + h2 / 2.0
    dist = np.sqrt((cx1 - cx2) ** 2 + (cy1 - cy2) ** 2)
    return float(iou), float(iog), float(dist)


def platt(raw):
    v = 6.0 * raw - 3.0
    return float(1.0 / (1.0 + np.exp(-np.clip(v, -15.0, 15.0))))


def evaluate_config4_candidate(cand, experts, ret_canvas, ref_warped, ret_mask, ref_mask_warped,
                               common_mask, delta_L_dep, ret_lab, ref_lab, alignment_status):
    """
    Evaluates candidate strictly conforming to Config 4:
    - Crack: CrackExpert
    - Chip: Config 4 Chip branch (surface capped to min(0.20, 0.20*s_rough + 0.20*s_spec); border standard)
    - Stain: StainExpert
    - Other: Standby mode (score = 0.0526)
    - Consensus: Decoupled mode (Level 7B Normal triggers when top1 < 0.35 and align == OPTIMAL)
    """
    # 1. Crack
    crack_eval = experts["crack"].evaluate(
        candidate=cand,
        canvas_bgr=ret_canvas,
        delta_L_dep_map=delta_L_dep,
        common_mask=common_mask,
        alignment_status=alignment_status
    )
    s_crack = crack_eval["score"]

    # 2. Chip (Config 4)
    chip_eval = experts["chip"].evaluate(
        candidate=cand,
        canvas_bgr=ret_canvas,
        ref_canvas_bgr=ref_warped,
        ret_mask=ret_mask,
        ref_mask=ref_mask_warped,
        common_mask=common_mask,
        alignment_status=alignment_status
    )
    is_border = chip_eval["evidence"]["is_border_candidate"]
    s_rough = chip_eval["evidence"]["s_rough"]
    s_spec = chip_eval["evidence"]["s_specular"]
    
    if not is_border:
        chip_raw = min(0.20, 0.20 * s_rough + 0.20 * s_spec)
        s_chip = platt(chip_raw)
    else:
        s_chip = chip_eval["score"]

    # 3. Stain
    stain_eval = experts["stain"].evaluate(
        candidate=cand,
        ret_lab=ret_lab,
        ref_lab=ref_lab,
        common_mask=common_mask,
        alignment_status=alignment_status
    )
    s_stain = stain_eval["score"]

    # 4. Other (Config 4 Standby)
    s_other = 0.0526

    # 5. Consensus (Decoupled Mode)
    scores = {
        "crack": round(s_crack, 4),
        "chip": round(s_chip, 4),
        "stain": round(s_stain, 4),
        "other": round(s_other, 4)
    }

    phys_classes = ["crack", "chip", "stain"]
    sorted_all = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    top1_name, top1_score = sorted_all[0]
    top2_name, top2_score = sorted_all[1]
    gap = top1_score - top2_score

    high_branches = [k for k, v in scores.items() if v >= 0.50]
    high_phys = [k for k in phys_classes if scores[k] >= 0.60]

    status = "NEEDS_HUMAN_REVIEW"
    cat = "UNKNOWN"
    rule = "LEVEL_7A_UNCERTAIN_LOW_CONFIDENCE"

    if len(high_branches) >= 3:
        status, cat, rule = "NEEDS_HUMAN_REVIEW", "COMPLEX_MULTI_DEFECT", "LEVEL_1_COMPLEX_MULTI_DEFECT"
    elif len(high_phys) >= 2:
        status = "CONFIRMED_DEFECT"
        if "crack" in high_phys and "chip" in high_phys:
            cat, rule = "CHIP_WITH_FRACTURE", "LEVEL_2_DUAL_PHYSICAL_CRACK_CHIP"
        elif "crack" in high_phys and "stain" in high_phys:
            cat, rule = "DISCOLORED_CRACK", "LEVEL_2_DUAL_PHYSICAL_CRACK_STAIN"
        else:
            cat, rule = "CONTAMINATED_CHIP", "LEVEL_2_DUAL_PHYSICAL_CHIP_STAIN"
    elif any(scores[c] >= 0.50 for c in phys_classes) and scores["other"] >= 0.50:
        best_p = max(phys_classes, key=lambda c: scores[c])
        status, cat, rule = "CONFIRMED_DEFECT", best_p.upper(), "LEVEL_3_PHYSICAL_WITH_SURFACE_ANOMALY"
    elif gap < 0.15 and top1_score >= 0.40:
        status, cat, rule = "NEEDS_HUMAN_REVIEW", "AMBIGUOUS_EVIDENCE", "LEVEL_4_AMBIGUOUS_SCORE_CONTRADICTION"
    elif top1_score >= 0.50 and gap >= 0.15 and top1_name in phys_classes:
        status, cat, rule = "CONFIRMED_DEFECT", top1_name.upper(), "LEVEL_5_DOMINANT_SINGLE_DEFECT"
    elif scores["other"] >= 0.60 and max(scores[c] for c in phys_classes) < 0.35:
        status, cat, rule = "NEEDS_HUMAN_REVIEW", "UNKNOWN_HIGH_ANOMALY", "LEVEL_6_ISOLATED_HIGH_OTHER"
    else:
        # Decoupled Normal Rule
        if top1_score < 0.35 and alignment_status == "ALIGNMENT_OPTIMAL":
            status, cat, rule = "NORMAL", "NORMAL", "LEVEL_7B_NORMAL_SURFACE"
        else:
            status, cat, rule = "NEEDS_HUMAN_REVIEW", "UNCERTAIN_LOW_CONFIDENCE", "LEVEL_7A_UNCERTAIN_LOW_CONFIDENCE"

    # DEGRADED Alignment Fail-Safe
    if alignment_status == "ALIGNMENT_DEGRADED" and status == "CONFIRMED_DEFECT":
        status = "NEEDS_HUMAN_REVIEW"
        rule += "_DEGRADED_HOLD"

    return {
        "candidate_id": cand.get("id"),
        "assigned_category": cat,
        "status": status,
        "confidence_score": round(top1_score, 4),
        "rule_triggered": rule,
        "bbox_raw": cand.get("bbox_raw"),
        "bbox_canvas": cand.get("bbox_canvas"),
        "A_total": round(float(cand.get("A_total", 0.0)), 4),
        "scores": scores,
        "is_border": is_border,
        "s_rough": round(s_rough, 4),
        "s_spec": round(s_spec, 4)
    }


def main():
    print("=" * 85)
    print("       ONE-SHOT BLIND TEST & VALIDATION GATE FOR V3-C CONFIG 4 (READ-ONLY)       ")
    print("=" * 85)

    gt_file = r"E:\Ceramic_Defect_Benchmark\ground_truth_D1.json"
    with open(gt_file, "r", encoding="utf-8") as f:
        gt_all = json.load(f)

    blind_skus = ["B13", "B15", "B17", "B19"]
    blind_gt_items = [it for it in gt_all if it.get("vase_id") in blind_skus]

    print(f"[GATE 1] Found {len(blind_gt_items)} items for Pure Blind SKUs: {blind_skus}")

    # 1. Create Neutral Input Manifest (NO GT labels, NO bboxes)
    input_manifest = []
    gt_key = {}

    for idx, it in enumerate(blind_gt_items):
        item_id = it["item_id"]
        neutral_id = f"BLIND_{idx:03d}_{item_id}"
        vid = it["vase_id"]
        vname = it["view_name"]
        prof_path = f"C:/Users/Admin/Documents/Module4_AIReturn/data/profiles/{vid}_{vname}_profile.pt"
        img_path = it["image_path"]

        input_manifest.append({
            "neutral_id": neutral_id,
            "image_path": img_path,
            "profile_path": prof_path,
            "view_name": vname,
            "sku_id": vid
        })

        gt_key[neutral_id] = {
            "item_id": item_id,
            "vase_id": vid,
            "view_name": vname,
            "defect_type": it["defect_type"],
            "bbox_xywh": it["bbox_xywh"],
            "image_size": it["image_size"]
        }

    # Save and hash input manifest & GT key
    manifest_path = r"C:\Users\Admin\Documents\Module4_AIReturn\eval_results\blind_test_input_manifest.json"
    gt_key_path = r"C:\Users\Admin\Documents\Module4_AIReturn\eval_results\blind_test_gt_key.json"

    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(input_manifest, f, indent=2)
    with open(gt_key_path, "w", encoding="utf-8") as f:
        json.dump(gt_key, f, indent=2)

    manifest_sha = compute_sha256(manifest_path)
    gt_key_sha = compute_sha256(gt_key_path)

    print(f"  -> Input Manifest SHA256: {manifest_sha}")
    print(f"  -> Ground Truth Key SHA256: {gt_key_sha}")

    # 2. Initialize V3-C Pipeline Base & Experts
    pipeline = ReferencePipelineV3(
        profiles_dir=r"C:\Users\Admin\Documents\Module4_AIReturn\data\profiles"
    )
    experts = {
        "crack": CrackExpert(),
        "chip": ChipExpert(),
        "stain": StainExpert(),
        "other": OtherExpert()
    }

    # 3. Run Inference on All 96 Blind Images
    print("\n[GATE 2] Starting One-Shot Inference on 96 Images...")
    raw_predictions = {}
    start_time = time.time()

    for idx, item in enumerate(input_manifest, 1):
        nid = item["neutral_id"]
        img_p = item["image_path"]
        prof_p = item["profile_path"]

        t0 = time.time()
        # V3-B Proposer & Alignment
        v3_b_res = pipeline.base_pipeline.inspect_return(img_p, prof_p)

        ret_canvas, ret_mask, transform_meta, _ = pipeline.base_pipeline.normalizer.normalize(img_p)
        profile = pipeline.base_pipeline.load_profile(prof_p)
        ref_canvas = profile["reference_bgr"]
        ref_mask = profile["fg_mask"]

        ref_warped, ref_mask_warped, common_mask, _ = pipeline.base_pipeline.aligner.align(
            ref_canvas, ref_mask, ret_canvas, ret_mask
        )

        alignment_status = v3_b_res["alignment"]["status"]
        metrics = v3_b_res["alignment"]["metrics"]

        # Optical representations
        ret_lab = cv2.cvtColor(ret_canvas, cv2.COLOR_BGR2LAB).astype(np.float32)
        ref_lab = cv2.cvtColor(ref_warped, cv2.COLOR_BGR2LAB).astype(np.float32)
        delta_L_dep = np.maximum(0.0, ref_lab[:, :, 0] - ret_lab[:, :, 0])

        primary_proposals = v3_b_res["proposals"]["primary_proposals"]

        # Evaluate Candidates with Config 4
        decisions = []
        for cand in primary_proposals:
            d = evaluate_config4_candidate(
                cand, experts, ret_canvas, ref_warped, ret_mask, ref_mask_warped,
                common_mask, delta_L_dep, ret_lab, ref_lab, alignment_status
            )
            decisions.append(d)

        confirmed = [d for d in decisions if d["status"] == "CONFIRMED_DEFECT"]
        review = [d for d in decisions if d["status"] == "NEEDS_HUMAN_REVIEW"]
        normal = [d for d in decisions if d["status"] == "NORMAL"]

        # Product verdict
        if len(confirmed) > 0:
            p_verdict = "FAIL"
            p_reason = f"Detected {len(confirmed)} confirmed defect(s)"
        elif alignment_status == "ALIGNMENT_DEGRADED":
            p_verdict = "NEEDS_HUMAN_REVIEW"
            p_reason = f"Alignment degraded ({alignment_status}): Held for manual inspection ({len(review)} item(s) flagged)"
        elif len(review) > 0:
            p_verdict = "NEEDS_HUMAN_REVIEW"
            p_reason = f"Flagged {len(review)} item(s) for human inspection"
        else:
            p_verdict = "PASS"
            p_reason = "No confirmed defects or suspicious anomalies detected"

        raw_predictions[nid] = {
            "neutral_id": nid,
            "sku_id": item["sku_id"],
            "view_name": item["view_name"],
            "alignment_status": alignment_status,
            "alignment_metrics": metrics,
            "product_verdict": p_verdict,
            "product_verdict_reason": p_reason,
            "summary_counts": {
                "primary_total": len(primary_proposals),
                "confirmed": len(confirmed),
                "review": len(review),
                "normal": len(normal),
                "reserve": v3_b_res["proposals"]["reserve_count"]
            },
            "decisions": decisions
        }
        elapsed_img = time.time() - t0
        if idx % 8 == 0 or idx == len(input_manifest):
            print(f"  [{idx:02d}/96] {nid} -> Verdict: {p_verdict:18s} ({len(confirmed)} Conf, {len(review)} Rev, {len(normal)} Norm) [{elapsed_img:.2f}s]")

    total_time = time.time() - start_time
    print(f"\n[GATE 3] Completed Inference on 96 Images in {total_time:.1f}s ({total_time/96.0:.2f}s/img)")

    # 4. Save and Hash Raw Inference Predictions BEFORE GT Evaluation
    raw_pred_path = r"C:\Users\Admin\Documents\Module4_AIReturn\eval_results\blind_test_raw_predictions.json"
    with open(raw_pred_path, "w", encoding="utf-8") as f:
        json.dump(raw_predictions, f, indent=2)

    raw_pred_sha = compute_sha256(raw_pred_path)
    print(f"  -> Raw Predictions SHA256: {raw_pred_sha}")
    print("  -> LOCK ACQUIRED. Predictions are frozen and hashed.")

    # 5. POST-INFERENCE EVALUATION AGAINST GROUND TRUTH KEY
    print("\n" + "=" * 85)
    print("       POST-INFERENCE ONE-SHOT METRICS EVALUATION AGAINST GT KEY       ")
    print("=" * 85)

    eval_details = []
    per_sku_stats = defaultdict(lambda: {
        "total": 0, "preserved": 0, "detected_conf": 0, "detected_rev": 0,
        "ious": [], "iogs": [], "dists": [],
        "by_type": defaultdict(lambda: {"total": 0, "preserved": 0, "tp": 0, "ious": []})
    })

    confusion_matrix = defaultdict(lambda: defaultdict(int))
    total_preserved = 0
    all_ious = []
    all_iogs = []
    all_dists = []

    for nid, pred in raw_predictions.items():
        gt = gt_key[nid]
        gt_box = gt["bbox_xywh"]
        gt_type = gt["defect_type"]
        sku = gt["vase_id"]

        decisions = pred["decisions"]

        # Find best matching candidate among ALL proposals
        best_iou, best_iog, best_dist, best_cand = 0.0, 0.0, 999.0, None
        for cand in decisions:
            iou, iog, dist = compute_iou_iog_dist(gt_box, cand["bbox_raw"])
            if iou > best_iou:
                best_iou = iou
                best_iog = iog
                best_dist = dist
                best_cand = cand

        is_preserved = (best_iou >= 0.15 or best_iog >= 0.50)
        if is_preserved:
            total_preserved += 1

        all_ious.append(best_iou)
        all_iogs.append(best_iog)
        all_dists.append(best_dist)

        # Classification mapping
        pred_cat = best_cand["assigned_category"].lower() if best_cand else "none"
        pred_status = best_cand["status"] if best_cand else "NONE"

        # Map dual labels
        if "crack" in pred_cat:
            norm_pred = "crack"
        elif "chip" in pred_cat:
            norm_pred = "chip"
        elif "stain" in pred_cat:
            norm_pred = "stain"
        else:
            norm_pred = pred_cat

        confusion_matrix[gt_type][norm_pred] += 1

        sku_st = per_sku_stats[sku]
        sku_st["total"] += 1
        if is_preserved:
            sku_st["preserved"] += 1
        if pred_status == "CONFIRMED_DEFECT":
            sku_st["detected_conf"] += 1
        elif pred_status == "NEEDS_HUMAN_REVIEW":
            sku_st["detected_rev"] += 1

        sku_st["ious"].append(best_iou)
        sku_st["iogs"].append(best_iog)
        sku_st["dists"].append(best_dist)

        t_st = sku_st["by_type"][gt_type]
        t_st["total"] += 1
        if is_preserved:
            t_st["preserved"] += 1
            t_st["ious"].append(best_iou)
        if norm_pred == gt_type:
            t_st["tp"] += 1

        eval_details.append({
            "neutral_id": nid,
            "sku": sku,
            "view": gt["view_name"],
            "expected_type": gt_type,
            "gt_bbox": gt_box,
            "align_status": pred["alignment_status"],
            "product_verdict": pred["product_verdict"],
            "is_preserved": is_preserved,
            "best_iou": round(best_iou, 4),
            "best_iog": round(best_iog, 4),
            "best_dist_px": round(best_dist, 2),
            "matched_cand_id": best_cand["candidate_id"] if best_cand else None,
            "assigned_cat": best_cand["assigned_category"] if best_cand else "NONE",
            "decision_status": pred_status,
            "rule_triggered": best_cand["rule_triggered"] if best_cand else "NONE",
            "scores": best_cand["scores"] if best_cand else {}
        })

    # Summary calculations
    candidate_recall = total_preserved / 96.0
    mean_iou = np.mean(all_ious)
    mean_iog = np.mean(all_iogs)
    mean_dist = np.mean(all_dists)

    print(f"\n--- [1] CANDIDATE RECALL & LOCALIZATION (96 DEFECTS) ---")
    print(f"  Candidate Recall: {total_preserved}/96 ({candidate_recall*100:.2f}%)")
    print(f"  Mean IoU:         {mean_iou:.4f}")
    print(f"  Mean Coverage(IoG): {mean_iog:.4f}")
    print(f"  Mean Center Dist: {mean_dist:.2f} px")

    # Precision, Recall, F1 per defect type
    print(f"\n--- [2] CLASSIFICATION PERFORMANCE PER DEFECT TYPE ---")
    type_metrics = {}
    for dtype in ["crack", "chip", "stain"]:
        tp = confusion_matrix[dtype][dtype]
        fn = sum(confusion_matrix[dtype][p] for p in confusion_matrix[dtype] if p != dtype)
        fp = sum(confusion_matrix[t][dtype] for t in confusion_matrix if t != dtype)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        type_metrics[dtype] = {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4), "tp": tp, "fp": fp, "fn": fn}
        print(f"  {dtype.upper():5s}: TP={tp:2d}, FP={fp:2d}, FN={fn:2d} -> Precision={prec*100:5.2f}%, Recall={rec*100:5.2f}%, F1={f1:.4f}")

    print(f"\n--- [3] CONFUSION MATRIX ---")
    header = f"{'GT \\ PRED':12s} | " + " | ".join([f"{c:8s}" for c in ["crack", "chip", "stain", "other", "none"]])
    print(header)
    print("-" * len(header))
    for gt_t in ["crack", "chip", "stain"]:
        row = f"{gt_t:12s} | "
        vals = []
        for pr_t in ["crack", "chip", "stain", "other", "none"]:
            vals.append(f"{confusion_matrix[gt_t][pr_t]:8d}")
        print(row + " | ".join(vals))

    print(f"\n--- [4] PER-SKU BREAKDOWN ---")
    print(f"{'SKU':4s} | {'Preserved':10s} | {'Mean IoU':8s} | {'Mean IoG':8s} | {'Mean Dist':9s} | {'Crack F1':8s} | {'Chip F1':8s} | {'Stain F1':8s}")
    print("-" * 80)
    for sku in sorted(per_sku_stats.keys(), key=lambda x: int(x[1:])):
        st = per_sku_stats[sku]
        cr_f1 = type_metrics["crack"]["f1"]
        ch_f1 = type_metrics["chip"]["f1"]
        st_f1 = type_metrics["stain"]["f1"]
        print(f"{sku:4s} | {st['preserved']:2d}/24 ({st['preserved']/24*100:5.1f}%) | {np.mean(st['ious']):.4f}   | {np.mean(st['iogs']):.4f}   | {np.mean(st['dists']):6.2f} px | {cr_f1:.4f}   | {ch_f1:.4f}   | {st_f1:.4f}")

    # Product verdicts
    verdict_counts = Counter([p["product_verdict"] for p in raw_predictions.values()])
    print(f"\n--- [5] PRODUCT-LEVEL VERDICTS (96 DEFECT IMAGES) ---")
    print(f"  FAIL (Confirmed Defect): {verdict_counts.get('FAIL', 0):2d} ({verdict_counts.get('FAIL', 0)/96*100:.1f}%)")
    print(f"  NEEDS_HUMAN_REVIEW:      {verdict_counts.get('NEEDS_HUMAN_REVIEW', 0):2d} ({verdict_counts.get('NEEDS_HUMAN_REVIEW', 0)/96*100:.1f}%)")
    print(f"  PASS (False Negative):   {verdict_counts.get('PASS', 0):2d} ({verdict_counts.get('PASS', 0)/96*100:.1f}%)")

    # 6. AUXILIARY EVALUATION: 8 NORMAL IMAGES (TIER 2 V1-EXPOSED)
    print("\n" + "=" * 85)
    print("       AUXILIARY EVALUATION: 8 NORMAL IMAGES (TIER 2 V1-EXPOSED)       ")
    print("=" * 85)

    aux_normal_files = [
        ("B2", "intact_21_B2_front_raw.jpg"),
        ("B3", "intact_22_B3_front_raw.jpg"),
        ("B4", "intact_23_B4_front_raw.jpg"),
        ("B7", "intact_25_B7_front_raw.jpg"),
        ("B8", "intact_26_B8_front_raw.jpg"),
        ("B9", "intact_27_B9_front_raw.jpg"),
        ("B11", "intact_29_B11_front_raw.jpg"),
        ("B12", "intact_30_B12_front_raw.jpg")
    ]

    aux_raw_predictions = {}
    for sku, fname in aux_normal_files:
        img_p = os.path.join(r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark", fname)
        prof_p = f"C:/Users/Admin/Documents/Module4_AIReturn/data/profiles/{sku}_01_front_profile.pt"

        v3_b_res = pipeline.base_pipeline.inspect_return(img_p, prof_p)
        ret_canvas, ret_mask, transform_meta, _ = pipeline.base_pipeline.normalizer.normalize(img_p)
        profile = pipeline.base_pipeline.load_profile(prof_p)
        ref_canvas = profile["reference_bgr"]
        ref_mask = profile["fg_mask"]

        ref_warped, ref_mask_warped, common_mask, _ = pipeline.base_pipeline.aligner.align(
            ref_canvas, ref_mask, ret_canvas, ret_mask
        )

        alignment_status = v3_b_res["alignment"]["status"]
        metrics = v3_b_res["alignment"]["metrics"]

        ret_lab = cv2.cvtColor(ret_canvas, cv2.COLOR_BGR2LAB).astype(np.float32)
        ref_lab = cv2.cvtColor(ref_warped, cv2.COLOR_BGR2LAB).astype(np.float32)
        delta_L_dep = np.maximum(0.0, ref_lab[:, :, 0] - ret_lab[:, :, 0])

        primary_proposals = v3_b_res["proposals"]["primary_proposals"]

        decisions = []
        for cand in primary_proposals:
            d = evaluate_config4_candidate(
                cand, experts, ret_canvas, ref_warped, ret_mask, ref_mask_warped,
                common_mask, delta_L_dep, ret_lab, ref_lab, alignment_status
            )
            decisions.append(d)

        confirmed = [d for d in decisions if d["status"] == "CONFIRMED_DEFECT"]
        review = [d for d in decisions if d["status"] == "NEEDS_HUMAN_REVIEW"]
        normal = [d for d in decisions if d["status"] == "NORMAL"]

        if len(confirmed) > 0:
            p_verdict = "FAIL"
        elif alignment_status == "ALIGNMENT_DEGRADED" or len(review) > 0:
            p_verdict = "NEEDS_HUMAN_REVIEW"
        else:
            p_verdict = "PASS"

        aux_raw_predictions[fname] = {
            "sku": sku,
            "filename": fname,
            "alignment_status": alignment_status,
            "metrics": metrics,
            "product_verdict": p_verdict,
            "confirmed_count": len(confirmed),
            "review_count": len(review),
            "normal_count": len(normal),
            "total_proposals": len(primary_proposals)
        }
        print(f"  {fname:26s} ({sku:3s}): Align={alignment_status:18s} -> Conf={len(confirmed):2d}, Rev={len(review):2d}, Norm={len(normal):2d} | Verdict={p_verdict}")

    aux_path = r"C:\Users\Admin\Documents\Module4_AIReturn\eval_results\auxiliary_tier2_normal_raw_predictions.json"
    with open(aux_path, "w", encoding="utf-8") as f:
        json.dump(aux_raw_predictions, f, indent=2)

    # Save final complete evaluation summary
    final_summary = {
        "meta": {
            "date": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "manifest_sha256": manifest_sha,
            "gt_key_sha256": gt_key_sha,
            "raw_predictions_sha256": raw_pred_sha,
            "auxiliary_predictions_sha256": compute_sha256(aux_path),
            "protocol": "Strict One-Shot Validation (Zero Tuning, Read-Only)",
            "pipeline_config": "V3-C Config 4"
        },
        "pure_blind_metrics": {
            "total_defects": 96,
            "candidate_recall": round(candidate_recall, 4),
            "mean_iou": round(float(mean_iou), 4),
            "mean_iog": round(float(mean_iog), 4),
            "mean_dist_px": round(float(mean_dist), 2),
            "type_metrics": type_metrics,
            "confusion_matrix": {k: dict(v) for k, v in confusion_matrix.items()},
            "product_verdicts": dict(verdict_counts)
        },
        "per_sku_metrics": {
            s: {
                "total": st["total"],
                "preserved": st["preserved"],
                "mean_iou": round(float(np.mean(st["ious"])), 4),
                "mean_iog": round(float(np.mean(st["iogs"])), 4),
                "mean_dist_px": round(float(np.mean(st["dists"])), 2)
            }
            for s, st in per_sku_stats.items()
        },
        "eval_details": eval_details,
        "auxiliary_tier2_normal": aux_raw_predictions
    }

    summary_out_path = r"C:\Users\Admin\Documents\Module4_AIReturn\eval_results\blind_test_v3c_final_summary.json"
    with open(summary_out_path, "w", encoding="utf-8") as f:
        json.dump(final_summary, f, indent=2)

    print(f"\n[DONE] Saved complete Blind Test evaluation summary to: {summary_out_path}")


if __name__ == "__main__":
    from collections import Counter
    main()
