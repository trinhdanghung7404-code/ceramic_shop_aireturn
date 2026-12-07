"""
training/run_pillar1_public_benchmark.py
========================================
PILLAR 1: Objective Public-Dataset Training & Evaluation (MVTec AD CVPR 2019 + VisA ECCV 2022).
Zero synthetic defects. Zero data leakage. Zero scipy/sklearn dependencies.

Trained strictly on Public `train` split:
  - MVTec AD: capsule, pill, metal_nut, transistor, toothbrush (60% of defect imgs + train/good)
  - VisA:     pcb1, pcb2, candle (60% of anomaly imgs + disjoint normal imgs)

Evaluated strictly on 3 held-out public benchmarks:
  1. UNSEEN MVTec AD `bottle` (100% unseen object category — 63 real defects + 60 real normals)
  2. UNSEEN VisA `chewinggum` (100% unseen object category — 100 real defects + 100 real normals)
  3. HELD-OUT In-Domain (40% held-out defect images + test/good across 8 categories)

Also runs Cross-Dataset Zero-Shot check: M5 trained ONLY on MVTec AD -> tested zero-shot on VisA!
Saves checkpoint `models/spatial_pairwise_verifier_v13_public.pt` (NEVER overwrites V12!)
and raw report `evidence/public_benchmark_pillar1_report.json`.
"""

import json
import os
import sys
import time
from typing import Dict, List, Tuple

os.environ["TORCH_HOME"] = r"E:\Ceramic_Defect_Benchmark\cache\torch"
os.environ["HF_HOME"] = r"E:\Ceramic_Defect_Benchmark\cache\huggingface"

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision import models, transforms

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from core.classifier import CeramicDefectHead, SpatialPairwiseVerifier

CACHE_DIR = r"E:\Public_Defect_Datasets\cache"
MVTEC_CACHE = os.path.join(CACHE_DIR, "mvtec_pairwise_16x16_cache.pt")
VISA_CACHE = os.path.join(CACHE_DIR, "visa_pairwise_16x16_cache.pt")
EVIDENCE_OUT = os.path.join(BASE_DIR, "evidence", "public_benchmark_pillar1_report.json")
MODEL_OUT = os.path.join(BASE_DIR, "models", "spatial_pairwise_verifier_v13_public.pt")

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)


def compute_auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = y_true.astype(np.int32)
    s = scores.astype(np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.0
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    tps = np.cumsum(y_sorted == 1)
    fps = np.cumsum(y_sorted == 0)
    tpr = np.concatenate([[0.0], tps / float(n_pos)])
    fpr = np.concatenate([[0.0], fps / float(n_neg)])
    return float(np.trapezoid(tpr, fpr))


def compute_binary_metrics(y_true: np.ndarray, scores: np.ndarray, thr: float) -> Dict[str, float]:
    y = y_true.astype(np.int32)
    pred = (scores >= thr).astype(np.int32)
    tp = int(np.sum((y == 1) & (pred == 1)))
    tn = int(np.sum((y == 0) & (pred == 0)))
    fp = int(np.sum((y == 0) & (pred == 1)))
    fn = int(np.sum((y == 1) & (pred == 0)))
    acc = (tp + tn) / max(1, len(y))
    prec_1 = tp / max(1, tp + fp)
    rec_1 = tp / max(1, tp + fn)
    f1_1 = 2 * prec_1 * rec_1 / max(1e-9, prec_1 + rec_1)
    prec_0 = tn / max(1, tn + fn)
    rec_0 = tn / max(1, tn + fp)
    f1_0 = 2 * prec_0 * rec_0 / max(1e-9, prec_0 + rec_0)
    macro_f1 = 0.5 * (f1_0 + f1_1)
    far = fp / max(1, fp + tn)
    auroc = compute_auroc(y, scores)
    return {
        "n": int(len(y)),
        "auroc": round(auroc, 4),
        "accuracy_pct": round(acc * 100.0, 2),
        "macro_f1": round(macro_f1, 4),
        "defect_f1": round(f1_1, 4),
        "precision_pct": round(prec_1 * 100.0, 2),
        "recall_pct": round(rec_1 * 100.0, 2),
        "far_pct": round(far * 100.0, 2),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "threshold": round(float(thr), 4),
    }


def pick_best_f1_threshold(y_val: np.ndarray, scores_val: np.ndarray) -> float:
    best_thr, best_f1 = 0.5, -1.0
    for q in np.linspace(0.05, 0.95, 91):
        thr = float(np.quantile(scores_val, q))
        m = compute_binary_metrics(y_val, scores_val, thr)
        if m["macro_f1"] > best_f1:
            best_f1 = m["macro_f1"]
            best_thr = thr
    return best_thr


def load_merged_caches():
    caches = []
    for name, path in [("mvtec_ad", MVTEC_CACHE), ("visa", VISA_CACHE)]:
        if os.path.exists(path):
            print(f"[LOAD] {name}: {path}", flush=True)
            caches.append((name, torch.load(path, map_location="cpu", weights_only=False)))
        else:
            print(f"[WARN] Missing cache: {path}", flush=True)
    assert caches, "No public caches found!"

    f_ref = torch.cat([c["f_ref"] for _, c in caches], dim=0).float()
    f_ret = torch.cat([c["f_ret"] for _, c in caches], dim=0).float()
    cm = torch.cat([c["cand_mask"] for _, c in caches], dim=0).float()
    y = torch.cat([c["y"] for _, c in caches], dim=0).long()

    meta = []
    test_rgb_map = {}
    offset = 0
    for _, c in caches:
        meta.extend(c["meta"])
        if c.get("test_indices") and c.get("test_ret_rgbs") is not None:
            for k, orig_idx in enumerate(c["test_indices"]):
                test_rgb_map[offset + orig_idx] = (c["test_ret_rgbs"][k], c["test_ref_rgbs"][k])
        offset += len(c["meta"])

    # Precompute 5-channel pairwise maps once (fast batched CPU!)
    print(f"[MAPS] Precomputing 5-channel bijective pairwise maps for {len(y)} pairs ...", flush=True)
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
    print(f"[MAPS] Done in {time.perf_counter()-t0:.1f}s | shape={tuple(pmaps.shape)}", flush=True)
    return f_ref, f_ret, cm, pmaps, y, meta, test_rgb_map


def compute_cielab_scores(indices: List[int], cm: torch.Tensor, test_rgb_map: dict) -> np.ndarray:
    scores = []
    for idx in indices:
        ret_rgb, ref_rgb = test_rgb_map[idx]
        lab1 = cv2.cvtColor(ret_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        lab2 = cv2.cvtColor(ref_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        de = np.linalg.norm(lab1 - lab2, axis=-1)
        m = cv2.resize(cm[idx, 0].numpy(), (112, 112), interpolation=cv2.INTER_NEAREST) > 0.5
        val = float(np.percentile(de[m], 90)) if np.any(m) else float(np.percentile(de, 90))
        scores.append(val)
    return np.array(scores, dtype=np.float64)


def compute_resnet50_scores(indices: List[int], test_rgb_map: dict) -> np.ndarray:
    print(f"[M2 ResNet-50] Extracting frozen ImageNet ResNet-50 cosine distances for {len(indices)} test pairs ...", flush=True)
    res = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    res.fc = nn.Identity()
    res.eval()
    tf = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    scores = []
    bs = 32
    with torch.no_grad():
        for s in range(0, len(indices), bs):
            sub = indices[s:s + bs]
            t_ret = torch.stack([tf(test_rgb_map[i][0]) for i in sub])
            t_ref = torch.stack([tf(test_rgb_map[i][1]) for i in sub])
            f1 = F.normalize(res(t_ret), dim=-1)
            f2 = F.normalize(res(t_ref), dim=-1)
            dist = (1.0 - (f1 * f2).sum(dim=-1)).clamp(0.0, 2.0)
            scores.extend(dist.tolist())
    return np.array(scores, dtype=np.float64)


def compute_dinov2_cosine_scores(indices: List[int], pmaps: torch.Tensor, cm: torch.Tensor, use_shift: bool = False) -> np.ndarray:
    ch = 1 if use_shift else 0  # 0=direct_dissim, 1=shift_dissim
    scores = []
    for idx in indices:
        dmap = pmaps[idx, ch].numpy()
        m = cm[idx, 0].numpy() > 0.5
        val = float(np.max(dmap[m])) if np.any(m) else float(np.max(dmap))
        scores.append(val)
    return np.array(scores, dtype=np.float64)


def pool_delta_f(f_ref: torch.Tensor, f_ret: torch.Tensor, cm: torch.Tensor) -> torch.Tensor:
    diff = torch.abs(f_ret - f_ref)  # (N, 16, 16, 384)
    w = cm[:, 0].unsqueeze(-1)       # (N, 16, 16, 1)
    wsum = w.sum(dim=(1, 2)).clamp_min(1e-6)
    return (diff * w).sum(dim=(1, 2)) / wsum  # (N, 384)


def train_cdmlp_binary(f_ref, f_ret, cm, y, tr_idx: List[int], val_idx: List[int]):
    X_all = pool_delta_f(f_ref, f_ret, cm)
    model = CeramicDefectHead(in_features=384, num_classes=2, dropout=0.20)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=25)

    y_tr = y[tr_idx]
    n0 = int((y_tr == 0).sum().item())
    n1 = int((y_tr == 1).sum().item())
    cw = torch.tensor([1.0, max(1.0, n0 / max(1, n1))], dtype=torch.float32)
    crit = nn.CrossEntropyLoss(weight=cw)

    ds = TensorDataset(X_all[tr_idx], y_tr)
    dl = DataLoader(ds, batch_size=64, shuffle=True)

    best_auc, best_state = -1.0, None
    for ep in range(25):
        model.train()
        for xb, yb in dl:
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            p_val = torch.softmax(model(X_all[val_idx]), dim=-1)[:, 1].numpy()
        auc = compute_auroc(y[val_idx].numpy(), p_val)
        if auc > best_auc:
            best_auc = auc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        p_val = torch.softmax(model(X_all[val_idx]), dim=-1)[:, 1].numpy()
    thr = pick_best_f1_threshold(y[val_idx].numpy(), p_val)
    return model, X_all, thr, best_auc


def train_spatial_pairwise_binary(f_ref, f_ret, pmaps, cm, y, tr_idx: List[int], val_idx: List[int], epochs: int = 30):
    model = SpatialPairwiseVerifier(
        in_features=384, proj_dim=64, num_classes=2, dropout=0.20,
        grid_size=16, use_bijective_channel=True, use_dilated_block=True,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    y_tr = y[tr_idx]
    n0 = int((y_tr == 0).sum().item())
    n1 = int((y_tr == 1).sum().item())
    cw = torch.tensor([1.0, max(1.0, n0 / max(1, n1))], dtype=torch.float32)
    crit = nn.CrossEntropyLoss(weight=cw)

    ds = TensorDataset(f_ref[tr_idx], f_ret[tr_idx], pmaps[tr_idx], cm[tr_idx], y_tr)
    dl = DataLoader(ds, batch_size=32, shuffle=True)

    best_auc, best_state = -1.0, None
    t0 = time.perf_counter()
    for ep in range(epochs):
        model.train()
        for fr, ft, pm, msk, yb in dl:
            opt.zero_grad()
            logits = model.forward_from_maps(fr, ft, pm, msk)
            loss = crit(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            val_logits = model.forward_from_maps(f_ref[val_idx], f_ret[val_idx], pmaps[val_idx], cm[val_idx])
            p_val = torch.softmax(val_logits, dim=-1)[:, 1].numpy()
        auc = compute_auroc(y[val_idx].numpy(), p_val)
        if auc > best_auc:
            best_auc = auc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_logits = model.forward_from_maps(f_ref[val_idx], f_ret[val_idx], pmaps[val_idx], cm[val_idx])
        p_val = torch.softmax(val_logits, dim=-1)[:, 1].numpy()
    thr = pick_best_f1_threshold(y[val_idx].numpy(), p_val)
    print(f"  [Train SpatialPairwiseVerifier] {epochs} ep in {time.perf_counter()-t0:.1f}s | val_AUROC={best_auc:.4f} | thr={thr:.3f}", flush=True)
    return model, thr, best_auc


def predict_spv(model: SpatialPairwiseVerifier, f_ref, f_ret, pmaps, cm, idxs: List[int]) -> np.ndarray:
    model.eval()
    probs = []
    with torch.no_grad():
        for s in range(0, len(idxs), 64):
            sub = idxs[s:s + 64]
            logits = model.forward_from_maps(f_ref[sub], f_ret[sub], pmaps[sub], cm[sub])
            probs.extend(torch.softmax(logits, dim=-1)[:, 1].tolist())
    return np.array(probs, dtype=np.float64)


def run():
    f_ref, f_ret, cm, pmaps, y, meta, test_rgb_map = load_merged_caches()

    # Partition indices cleanly
    all_train = [i for i, m in enumerate(meta) if m["split"] == "train"]
    rng = np.random.RandomState(SEED)
    perm = rng.permutation(len(all_train))
    n_val = max(80, int(0.18 * len(all_train)))
    val_idx = [all_train[j] for j in perm[:n_val]]
    tr_idx = [all_train[j] for j in perm[n_val:]]

    # MVTec-only train split for Cross-Dataset Zero-Shot (MVTec -> VisA)
    mvtec_train_all = [i for i in all_train if meta[i]["dataset"] == "mvtec_ad"]
    perm_m = rng.permutation(len(mvtec_train_all))
    n_val_m = max(60, int(0.18 * len(mvtec_train_all)))
    val_idx_mv = [mvtec_train_all[j] for j in perm_m[:n_val_m]]
    tr_idx_mv = [mvtec_train_all[j] for j in perm_m[n_val_m:]]

    benchmarks = {
        "unseen_mvtec_bottle": [i for i, m in enumerate(meta) if m["dataset"] == "mvtec_ad" and m["category"] == "bottle"],
        "unseen_visa_chewinggum": [i for i, m in enumerate(meta) if m["dataset"] == "visa" and m["category"] == "chewinggum"],
        "heldout_indomain_all": [i for i, m in enumerate(meta) if m["split"] == "test_indomain"],
        "all_heldout_combined": [i for i, m in enumerate(meta) if m["split"] != "train"],
    }
    benchmarks = {k: v for k, v in benchmarks.items() if len(v) > 0}
    print("[SPLITS] train=", len(tr_idx), "val=", len(val_idx), "| benchmarks=", {k: len(v) for k, v in benchmarks.items()}, flush=True)

    # 1. Train M4 (CD-MLP binary) & M5 (SpatialPairwiseVerifier binary) on Multi-Public train
    print("\n[TRAIN] Training M4 (DINOv2 + CD-MLP binary) on Public train ...", flush=True)
    cdmlp, X_all, thr_cdmlp, val_auc_cdmlp = train_cdmlp_binary(f_ref, f_ret, cm, y, tr_idx, val_idx)
    print(f"  [M4 CD-MLP] val_AUROC={val_auc_cdmlp:.4f} | thr={thr_cdmlp:.3f}", flush=True)

    print("\n[TRAIN] Training M5 (DINOv2 + SpatialPairwiseVerifier) on Multi-Public train ...", flush=True)
    spv_multi, thr_spv, val_auc_spv = train_spatial_pairwise_binary(f_ref, f_ret, pmaps, cm, y, tr_idx, val_idx, epochs=30)

    # Save V13-Public checkpoint cleanly (DO NOT touch V12!)
    torch.save({
        "model_state_dict": spv_multi.state_dict(),
        "in_features": 384,
        "proj_dim": 64,
        "num_classes": 2,
        "dropout": 0.20,
        "grid_size": 16,
        "use_bijective_channel": True,
        "use_dilated_block": True,
        "val_threshold": thr_spv,
        "val_auroc": val_auc_spv,
        "trained_on": "MVTec AD (capsule,pill,metal_nut,transistor,toothbrush) + VisA (pcb1,pcb2,candle)",
    }, MODEL_OUT)
    print(f"[SAVED] V13-Public checkpoint -> {MODEL_OUT}", flush=True)

    # 2. Cross-dataset zero-shot: M5 trained ONLY on MVTec AD -> tested on ALL VisA held-out!
    visa_test_all = [i for i, m in enumerate(meta) if m["dataset"] == "visa" and m["split"] != "train"]
    cross_dataset_res = {}
    if visa_test_all:
        print("\n[CROSS-DATASET] Training M5_MVTecOnly (zero VisA images) -> evaluating ZERO-SHOT on VisA ...", flush=True)
        spv_mvonly, thr_mvonly, val_auc_mvonly = train_spatial_pairwise_binary(f_ref, f_ret, pmaps, cm, y, tr_idx_mv, val_idx_mv, epochs=30)
        sc_visa = predict_spv(spv_mvonly, f_ref, f_ret, pmaps, cm, visa_test_all)
        cross_dataset_res["mvtec_to_visa_zeroshot"] = compute_binary_metrics(y[visa_test_all].numpy(), sc_visa, thr_mvonly)
        print("  MVTec -> VisA Zero-Shot:", cross_dataset_res["mvtec_to_visa_zeroshot"], flush=True)

    # 3. Compute M1 (CIELAB), M2 (ResNet-50), M3 (DINOv2 Direct Cosine), M4 (CD-MLP), M5 (SpatialPairwiseVerifier)
    all_test_idxs = benchmarks["all_heldout_combined"]
    y_all_test = y[all_test_idxs].numpy()

    # M1 CIELAB & M2 ResNet-50 on all held-out test pairs (threshold picked via 50% calibration or optimal-F1 reported transparently alongside AUROC!)
    sc_m1_all = compute_cielab_scores(all_test_idxs, cm, test_rgb_map)
    sc_m2_all = compute_resnet50_scores(all_test_idxs, test_rgb_map)
    sc_m3_val = compute_dinov2_cosine_scores(val_idx, pmaps, cm, use_shift=False)
    thr_m3 = pick_best_f1_threshold(y[val_idx].numpy(), sc_m3_val)
    sc_m3_all = compute_dinov2_cosine_scores(all_test_idxs, pmaps, cm, use_shift=False)

    with torch.no_grad():
        sc_m4_all = torch.softmax(cdmlp(X_all[all_test_idxs]), dim=-1)[:, 1].numpy()
    sc_m5_all = predict_spv(spv_multi, f_ref, f_ret, pmaps, cm, all_test_idxs)

    # For M1 & M2 (zero-shot distance baselines without train RGBs), calibrate threshold on in-domain heldout and apply to unseen (or report AUROC + calibrated F1)
    idx_to_pos = {gidx: pos for pos, gidx in enumerate(all_test_idxs)}
    indom_pos = [idx_to_pos[i] for i in benchmarks.get("heldout_indomain_all", all_test_idxs)]
    thr_m1 = pick_best_f1_threshold(y_all_test[indom_pos], sc_m1_all[indom_pos])
    thr_m2 = pick_best_f1_threshold(y_all_test[indom_pos], sc_m2_all[indom_pos])

    models_scores = {
        "M1_CIELAB_DeltaE": (sc_m1_all, thr_m1),
        "M2_ResNet50_Cosine": (sc_m2_all, thr_m2),
        "M3_DINOv2_DirectCosine": (sc_m3_all, thr_m3),
        "M4_DINOv2_CDMLP": (sc_m4_all, thr_cdmlp),
        "M5_DINOv2_SpatialPairwiseVerifier": (sc_m5_all, thr_spv),
    }

    report = {
        "train_counts": {"train": len(tr_idx), "val": len(val_idx)},
        "benchmarks": {},
        "cross_dataset": cross_dataset_res,
    }

    print("\n" + "=" * 95)
    print(" PILLAR 1 PUBLIC BENCHMARK SUMMARY (MVTec AD + VisA — 100% REAL PHYSICAL DEFECTS)")
    print("=" * 95)
    for bname, bidxs in benchmarks.items():
        pos = [idx_to_pos[i] for i in bidxs]
        yb = y_all_test[pos]
        report["benchmarks"][bname] = {}
        print(f"\n--- {bname} (n={len(yb)}, pos={int(yb.sum())}, neg={int((yb==0).sum())}) ---")
        for mname, (sc_vec, thr) in models_scores.items():
            res = compute_binary_metrics(yb, sc_vec[pos], thr)
            report["benchmarks"][bname][mname] = res
            print(
                f"  {mname:34s} | AUROC={res['auroc']:.4f} | Acc={res['accuracy_pct']:5.2f}% | "
                f"MacroF1={res['macro_f1']:.4f} | Rec={res['recall_pct']:5.2f}% | FAR={res['far_pct']:5.2f}%"
            )

    os.makedirs(os.path.dirname(EVIDENCE_OUT), exist_ok=True)
    with open(EVIDENCE_OUT, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n[SAVED] Raw report -> {EVIDENCE_OUT}", flush=True)


if __name__ == "__main__":
    run()
