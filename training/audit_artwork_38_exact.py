import sys, os, json
sys.path.insert(0, r"C:\Users\Admin\Documents\Module4_AIReturn")

with open(r"C:\Users\Admin\Documents\Module4_AIReturn\eval_results\system_matrix_v4_simulation.json") as f:
    sys_mat = json.load(f)

with open(r"C:\Users\Admin\Documents\Module4_AIReturn\eval_results\crack_median_skeleton_simulation.json") as f:
    crack_sim = json.load(f)

with open(r"C:\Users\Admin\Documents\Module4_AIReturn\eval_results\audit_109_false_positives_detailed.json") as f:
    fp109 = json.load(f)

art_records = [c for c in fp109["detailed_candidate_records"] if c["cause_group"] == "GROUP_3_PAINTED_ARTWORK_MISALIGNMENT"]
crack_map = {r["cand_id"]: r for r in crack_sim if not r["is_gt"]}

# We want the exact decision for each of the 38 artwork candidates under:
# Config 0 (Baseline)
# Config 1 (Chip V4)
# Config 2 (Chip V4 + Median Crack)

from v3 import ReferencePipelineV3
from v3.fusion.consensus import EvidenceConsensusEngine
import cv2, numpy as np

p = ReferencePipelineV3()
engine = EvidenceConsensusEngine()

prof_id_map = {
    "intact_01_B1_front": "B1_01_front",
    "intact_02_B1_back": "B1_02_back",
    "intact_05_B5_front": "B5_01_front",
    "intact_09_B14_front": "B14_01_front",
    "intact_17_B22_front": "B22_01_front"
}

image_cache = {}
def get_ctx(img_id):
    if img_id in image_cache:
        return image_cache[img_id]
    img_p = f"C:\\Users\\Admin\\Documents\\Module4_AIReturn\\data\\intact_30_benchmark\\{img_id}.png"
    prof_p = f"C:\\Users\\Admin\\Documents\\Module4_AIReturn\\data\\profiles\\{prof_id_map[img_id]}_profile.pt"
    norm_res = p.base_pipeline.normalizer.normalize(img_p)
    prof = p.load_profile(prof_p)
    ref_w, ref_m_w, common_m, _ = p.base_pipeline.aligner.align(prof["reference_bgr"], prof["fg_mask"], norm_res[0], norm_res[1])
    rep = p.inspect_return(img_p, prof_p)
    image_cache[img_id] = {
        "ret_c": norm_res[0], "ret_m": norm_res[1], "ref_w": ref_w, "ref_m_w": ref_m_w,
        "common_m": common_m, "align_status": rep["alignment"]["status"],
        "all_cands": {c["candidate_id"]: c for c in rep["confirmed_defects"] + rep["needs_human_review_items"] + rep["normal_candidates"]}
    }
    return image_cache[img_id]

table_38 = []
for a in art_records:
    cid = a["candidate_id"]
    img = a["image_id"]
    ctx = get_ctx(img)
    cand = ctx["all_cands"][cid]
    align_st = ctx["align_status"]
    
    bx, by, bw, bh = cand["bbox_canvas"]
    
    # Chip V4
    c_ev = cand["expert_evidence"]["CHIP"]["evidence"]
    inw = float(c_ev.get("signed_inward_deficit_px", 0.0))
    _, d_area = p.base_pipeline.proposer.compute_signed_inward_deficit(cand["bbox_canvas"], ctx["ret_m"], ctx["ref_m_w"])
    val = (inw - 3.0) / 2.5
    s_def = float(1.0 / (1.0 + np.exp(-np.clip(val, -15.0, 15.0)))) * min(1.0, d_area / 40.0)
    s_tan = c_ev.get("s_tangent", 0.0)
    s_rough = c_ev.get("s_rough", 0.0)
    s_spec = c_ev.get("s_specular", 0.0)
    is_b = c_ev.get("is_border_candidate", False)
    if is_b:
        chip_v4_raw = 0.40 * s_def + 0.30 * (s_tan * s_def) + 0.15 * (s_rough * s_def) + 0.15 * s_spec
    else:
        chip_v4_raw = (0.15 / 0.30) * s_rough + (0.15 / 0.30) * s_spec

    # Median Crack
    csim = crack_map[cid]
    m25 = csim["masks"]["tau_mask_25"]
    med_skel = m25["median_skel"]
    phi_135 = m25["phi_values"]["phi_135"]
    
    cr_ev = cand["expert_evidence"]["CRACK"]["evidence"]
    psi = cr_ev.get("psi_groove", 0.0)
    omega = cr_ev.get("omega_skeleton", 0.0)
    theta = cr_ev.get("theta_coherence", 0.0)
    l_skel = m25["skel_len"]
    groove_len = cr_ev.get("groove_length_px", 0)
    if l_skel < 15 or groove_len < 15:
        psi, omega, theta = 0.0, 0.0, 0.0
    kappa_drift = cr_ev.get("kappa_drift", 1.0)
    crack_median_raw = float(np.clip((0.35 * phi_135 + 0.25 * psi + 0.25 * omega + 0.15 * theta) * kappa_drift, 0.0, 1.0))
    
    # Decisions
    # Config 0
    d0 = engine.fuse_and_resolve(cand, cand["expert_evidence"], alignment_status=align_st)
    
    # Config 1
    exp_c1 = {k: v.copy() for k, v in cand["expert_evidence"].items()}
    exp_c1["CHIP"] = {"score": round(chip_v4_raw, 4), "evidence": exp_c1["CHIP"]["evidence"]}
    d1 = engine.fuse_and_resolve(cand, exp_c1, alignment_status=align_st)
    
    # Config 2
    exp_c2 = {k: v.copy() for k, v in cand["expert_evidence"].items()}
    exp_c2["CHIP"] = {"score": round(chip_v4_raw, 4), "evidence": exp_c2["CHIP"]["evidence"]}
    exp_c2["CRACK"] = {"score": round(crack_median_raw, 4), "evidence": exp_c2["CRACK"]["evidence"]}
    d2 = engine.fuse_and_resolve(cand, exp_c2, alignment_status=align_st)

    table_38.append({
        "img": img,
        "cid": cid,
        "med_skel": med_skel,
        "phi_135": phi_135,
        "orig_crack_raw": cand["expert_evidence"]["CRACK"]["score"],
        "sim_crack_raw": round(crack_median_raw, 4),
        "fused_c0_crack": d0["fused_scores"]["crack"],
        "fused_c2_crack": d2["fused_scores"]["crack"],
        "other_scores_c2": {k: d2["fused_scores"][k] for k in ["chip", "stain", "other"]},
        "status_c0": d0["status"],
        "status_c1": d1["status"],
        "status_c2": d2["status"],
        "cat_c2": d2["assigned_category"],
        "rule_c2": d2["rule_triggered"]
    })

print("=== EXACT SUMMARY OF 38 ARTWORK CANDIDATES ACROSS CONFIGS ===")
for cfg, key in [("Config 0", "status_c0"), ("Config 1", "status_c1"), ("Config 2", "status_c2")]:
    counts = {}
    for r in table_38:
        st = r[key]
        counts[st] = counts.get(st, 0) + 1
    print(f"{cfg}: {counts}")

with open(r"C:\Users\Admin\Documents\Module4_AIReturn\eval_results\artwork_38_complete_audit_table.json", "w") as f:
    json.dump(table_38, f, indent=2)
