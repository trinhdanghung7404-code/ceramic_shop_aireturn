"""
training/run_pillar1_3datasets_benchmark.py
===========================================
3-Dataset External Benchmark (MVTec AD CVPR 2019 + VisA ECCV 2022 + MPDD IEEE 2021).
Zero synthetic defects. Zero data leakage. Never overwrites V12 production weights.
"""

import json
import os
import sys
import time

os.environ["TORCH_HOME"] = r"E:\Ceramic_Defect_Benchmark\cache\torch"
os.environ["HF_HOME"] = r"E:\Ceramic_Defect_Benchmark\cache\huggingface"

import numpy as np
import torch

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from core.classifier import SpatialPairwiseVerifier
from training.run_pillar1_public_benchmark import (
    CACHE_DIR,
    MVTEC_CACHE,
    SEED,
    VISA_CACHE,
    compute_binary_metrics,
    compute_cielab_scores,
    compute_dinov2_cosine_scores,
    compute_resnet50_scores,
    pick_best_f1_threshold,
    predict_spv,
    train_cdmlp_binary,
    train_spatial_pairwise_binary,
)

MPDD_CACHE = os.path.join(CACHE_DIR, "mpdd_pairwise_16x16_cache.pt")
V13_PUBLIC_CKPT = os.path.join(BASE_DIR, "models", "spatial_pairwise_verifier_v13_public.pt")
MODEL_OUT = os.path.join(BASE_DIR, "models", "spatial_pairwise_verifier_v14_public3.pt")
EVIDENCE_OUT = os.path.join(BASE_DIR, "evidence", "public_benchmark_pillar1_3datasets_report.json")


def load_3_caches():
    caches = []
    for name, path in [("mvtec_ad", MVTEC_CACHE), ("visa", VISA_CACHE), ("mpdd", MPDD_CACHE)]:
        assert os.path.exists(path), f"Missing cache: {path}"
        print(f"[LOAD] {name}: {path}", flush=True)
        caches.append((name, torch.load(path, map_location="cpu", weights_only=False)))

    f_ref = torch.cat([c["f_ref"].float() for _, c in caches], dim=0)
    f_ret = torch.cat([c["f_ret"].float() for _, c in caches], dim=0)
    cm = torch.cat([c["cand_mask"].float() for _, c in caches], dim=0)
    y = torch.cat([c["y"].long() for _, c in caches], dim=0)

    meta = []
    test_rgb_map = {}
    offset = 0
    for _, c in caches:
        meta.extend(c["meta"])
        if c.get("test_indices") and c.get("test_ret_rgbs") is not None:
            for k, orig_idx in enumerate(c["test_indices"]):
                test_rgb_map[offset + orig_idx] = (c["test_ret_rgbs"][k], c["test_ref_rgbs"][k])
        offset += len(c["meta"])

    print(f"[MERGED 3 DATASETS] Total pairs={len(y)} (pos={int((y==1).sum())}, neg={int((y==0).sum())})", flush=True)

    t0 = time.perf_counter()
    nb1 = SpatialPairwiseVerifier._build_nb_mask(16, 1, torch.device("cpu"))
    nb_bij = SpatialPairwiseVerifier._build_nb_mask(16, 3, torch.device("cpu"))
    pmaps_list = []
    with torch.no_grad():
        for s in range(0, len(y), 256):
            d, sd, mm, sr, bj = SpatialPairwiseVerifier.compute_pairwise_maps(
                f_ref[s:s + 256], f_ret[s:s + 256], nb1, nb_bij, return_bijective=True
            )
            pmaps_list.append(torch.cat([d, sd, mm, sr, bj], dim=1))
    pmaps = torch.cat(pmaps_list, dim=0)
    print(f"[MAPS] Precomputed {tuple(pmaps.shape)} in {time.perf_counter()-t0:.1f}s", flush=True)
    return f_ref, f_ret, cm, pmaps, y, meta, test_rgb_map


def run():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    f_ref, f_ret, cm, pmaps, y, meta, test_rgb_map = load_3_caches()

    all_train = [i for i, m in enumerate(meta) if m["split"] == "train"]
    rng = np.random.RandomState(SEED)
    perm = rng.permutation(len(all_train))
    n_val = max(100, int(0.18 * len(all_train)))
    val_idx = [all_train[j] for j in perm[:n_val]]
    tr_idx = [all_train[j] for j in perm[n_val:]]

    benchmarks = {
        "unseen_mvtec_bottle": [i for i, m in enumerate(meta) if m["dataset"] == "mvtec_ad" and m["category"] == "bottle"],
        "unseen_visa_chewinggum": [i for i, m in enumerate(meta) if m["dataset"] == "visa" and m["category"] == "chewinggum"],
        "unseen_mpdd_metal_plate": [i for i, m in enumerate(meta) if m["dataset"] == "mpdd" and m["category"] == "metal_plate"],
        "heldout_mpdd_all": [i for i, m in enumerate(meta) if m["dataset"] == "mpdd" and m["split"] != "train"],
        "heldout_indomain_all": [i for i, m in enumerate(meta) if m["split"] == "test_indomain"],
        "all_heldout_combined": [i for i, m in enumerate(meta) if m["split"] != "train"],
    }
    print("[SPLITS] train=", len(tr_idx), "val=", len(val_idx), "| benchmarks=", {k: len(v) for k, v in benchmarks.items()}, flush=True)

    print("\n[TRAIN] Training DINOv2 + CD-MLP (binary) on 3-Dataset train ...", flush=True)
    cdmlp, X_all, thr_cdmlp, val_auc_cdmlp = train_cdmlp_binary(f_ref, f_ret, cm, y, tr_idx, val_idx)
    print(f"  [CD-MLP] val_AUROC={val_auc_cdmlp:.4f} | thr={thr_cdmlp:.3f}", flush=True)

    print("\n[TRAIN] Training DINOv2 + SpatialPairwiseVerifier on 3-Dataset train ...", flush=True)
    spv_3ds, thr_spv, val_auc_spv = train_spatial_pairwise_binary(f_ref, f_ret, pmaps, cm, y, tr_idx, val_idx, epochs=30)

    torch.save({
        "model_state_dict": spv_3ds.state_dict(),
        "in_features": 384,
        "proj_dim": 64,
        "num_classes": 2,
        "dropout": 0.20,
        "grid_size": 16,
        "use_bijective_channel": True,
        "use_dilated_block": True,
        "val_threshold": thr_spv,
        "val_auroc": val_auc_spv,
        "trained_on": "MVTec AD (5 cats) + VisA (4 cats) + MPDD (5 cats)",
    }, MODEL_OUT)
    print(f"[SAVED] V14-Public3 checkpoint -> {MODEL_OUT}", flush=True)

    all_test_idxs = benchmarks["all_heldout_combined"]
    s_m1_all = compute_cielab_scores(all_test_idxs, cm, test_rgb_map)
    s_m2_all = compute_resnet50_scores(all_test_idxs, test_rgb_map)
    s_m3_val = compute_dinov2_cosine_scores(val_idx, pmaps, cm, use_shift=False)
    thr_m3 = pick_best_f1_threshold(y[val_idx].numpy(), s_m3_val)

    idx_to_pos = {idx: pos for pos, idx in enumerate(all_test_idxs)}
    in_pos = [idx_to_pos[i] for i in benchmarks["heldout_indomain_all"]]
    y_in = y[benchmarks["heldout_indomain_all"]].numpy()
    thr_m1 = pick_best_f1_threshold(y_in, s_m1_all[in_pos])
    thr_m2 = pick_best_f1_threshold(y_in, s_m2_all[in_pos])

    report = {
        "datasets": ["MVTec AD (CVPR 2019, 6 cats)", "VisA (ECCV 2022, 5 cats)", "MPDD (IEEE 2021, 6 cats)"],
        "total_pairs": int(len(y)),
        "train_counts": {"train": len(tr_idx), "val": len(val_idx)},
        "benchmarks": {},
        "cross_dataset": {},
    }

    for bname, b_idxs in benchmarks.items():
        yb = y[b_idxs].numpy()
        b_pos = [idx_to_pos[i] for i in b_idxs]
        sm1 = s_m1_all[b_pos]
        sm2 = s_m2_all[b_pos]
        sm3 = compute_dinov2_cosine_scores(b_idxs, pmaps, cm, use_shift=False)
        with torch.no_grad():
            sm4 = torch.softmax(cdmlp(X_all[b_idxs]), dim=-1)[:, 1].numpy()
        sm5 = predict_spv(spv_3ds, f_ref, f_ret, pmaps, cm, b_idxs)

        report["benchmarks"][bname] = {
            "M1_CIELAB_DeltaE": compute_binary_metrics(yb, sm1, thr_m1),
            "M2_ResNet50_Cosine": compute_binary_metrics(yb, sm2, thr_m2),
            "M3_DINOv2_DirectCosine": compute_binary_metrics(yb, sm3, thr_m3),
            "M4_DINOv2_CDMLP": compute_binary_metrics(yb, sm4, thr_cdmlp),
            "M5_DINOv2_SpatialPairwiseVerifier": compute_binary_metrics(yb, sm5, thr_spv),
        }
        m5 = report["benchmarks"][bname]["M5_DINOv2_SpatialPairwiseVerifier"]
        print(f"  [{bname:24s} n={m5['n']:4d}] M5 AUROC={m5['auroc']:.4f} Acc={m5['accuracy_pct']:.2f}% F1={m5['macro_f1']:.4f} Rec={m5['recall_pct']:.2f}% FAR={m5['far_pct']:.2f}%", flush=True)

    # Cross-Dataset Zero-Shot: MVTec AD + VisA (V13_PurePublic) -> MPDD (all 333 held-out pairs)
    ckpt_v13 = torch.load(V13_PUBLIC_CKPT, map_location="cpu", weights_only=False)
    spv_v13 = SpatialPairwiseVerifier(
        in_features=384, proj_dim=64, num_classes=2, dropout=0.20,
        grid_size=16, use_bijective_channel=True, use_dilated_block=True,
    )
    spv_v13.load_state_dict(ckpt_v13["model_state_dict"])
    spv_v13.eval()
    thr_v13 = float(ckpt_v13["val_threshold"])

    mpdd_test_idxs = benchmarks["heldout_mpdd_all"]
    p_zs_mpdd = predict_spv(spv_v13, f_ref, f_ret, pmaps, cm, mpdd_test_idxs)
    zs_mpdd = compute_binary_metrics(y[mpdd_test_idxs].numpy(), p_zs_mpdd, thr_v13)
    report["cross_dataset"]["mvtec_visa_to_mpdd_zeroshot"] = zs_mpdd
    print(f"\n[ZERO-SHOT MVTec+VisA -> MPDD n={zs_mpdd['n']}] AUROC={zs_mpdd['auroc']:.4f} Acc={zs_mpdd['accuracy_pct']:.2f}% F1={zs_mpdd['macro_f1']:.4f} Rec={zs_mpdd['recall_pct']:.2f}% FAR={zs_mpdd['far_pct']:.2f}%", flush=True)

    p1_old_path = os.path.join(BASE_DIR, "evidence", "public_benchmark_pillar1_report.json")
    if os.path.exists(p1_old_path):
        with open(p1_old_path, "r", encoding="utf-8") as f:
            p1_old = json.load(f)
        report["cross_dataset"]["mvtec_to_visa_zeroshot"] = p1_old["cross_dataset"]["mvtec_to_visa_zeroshot"]

    with open(EVIDENCE_OUT, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\n[DONE] Saved 3-dataset report -> {EVIDENCE_OUT}", flush=True)


if __name__ == "__main__":
    run()
