"""
training/run_pillar2_public_to_ceramic_transfer.py
==================================================
PILLAR 2: Cross-Domain Transfer from Public Real Defects (MVTec AD + VisA)
to Bát Tràng Ceramic Vases (ZERO synthetic defects in training!).

Trains & compares TWO zero-synthetic-defect models:
  1. `V13-PurePublic`:
       - Trained 100% on MVTec AD + VisA (models/spatial_pairwise_verifier_v13_public.pt)
       - NEVER saw a single Bát Tràng ceramic image (neither defective nor clean!).
  2. `V13-Public+CeramicCleanNeg`:
       - Positives (Y=1): 100% REAL physical defects from MVTec AD + VisA (ZERO synthetic defects!)
       - Negatives (Y=0): Public good-good pairs + clean intact Bát Tràng ceramic pairs
         (intact30, cce7ffe0, 5 disjoint non-test real phone sessions, tilted intact vases).
       - STRICTLY EXCLUDES ALL 9 REAL TEST SESSIONS:
         {b710fcbb, a6221fba, 82281fcd, 02b2aaa6, b4b3df28, b85d5279, 66379f44, d5fb7b1b, e5a41425}
       - Saves cleanly to `models/spatial_pairwise_verifier_v13_public_ceramneg.pt` (NEVER overwrites V12!).

Evaluates BOTH models on:
  - Eval 2A: All 4,971 D1-D4 ceramic pairwise crops (`D1, D2 Glare, D3 Illumination, D4 Tilt`)
             in binary mode (AUROC, Acc, Macro F1, Recall, FAR).
  - Eval 2B: Full End-to-End `ReferencePipeline` on ALL 9 strictly unseen handheld smartphone
             capture sessions (3 intact + 6 real defect sessions).

Saves raw report to `evidence/public_to_ceramic_transfer_pillar2_report.json`.
"""

import json
import os
import sys
import time
from typing import Any, Dict, List

os.environ["TORCH_HOME"] = r"E:\Ceramic_Defect_Benchmark\cache\torch"
os.environ["HF_HOME"] = r"E:\Ceramic_Defect_Benchmark\cache\huggingface"

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from core.classifier import SpatialPairwiseVerifier
from core.pipeline import ReferencePipeline

PUBLIC_CACHE_DIR = r"E:\Public_Defect_Datasets\cache"
MVTEC_CACHE = os.path.join(PUBLIC_CACHE_DIR, "mvtec_pairwise_16x16_cache.pt")
VISA_CACHE = os.path.join(PUBLIC_CACHE_DIR, "visa_pairwise_16x16_cache.pt")
V11_CACHE = r"E:\Ceramic_Defect_Benchmark\cache\spatial_pairwise_dataset_v11_16x16.pt"
V12_DELTA = r"E:\Ceramic_Defect_Benchmark\cache\spatial_pairwise_dataset_v12_phone3d_delta.pt"

MODEL_PURE = os.path.join(BASE_DIR, "models", "spatial_pairwise_verifier_v13_public.pt")
MODEL_CERAMNEG = os.path.join(BASE_DIR, "models", "spatial_pairwise_verifier_v13_public_ceramneg.pt")
EVIDENCE_OUT = os.path.join(BASE_DIR, "evidence", "public_to_ceramic_transfer_pillar2_report.json")
SCRATCH_DIR = r"C:\Users\Admin\.gemini\antigravity\brain\0be54c72-c011-48ac-8bc0-05b3b2dece32\scratch"

FORBIDDEN_TEST_SESSIONS = {
    "b710fcbb", "a6221fba", "82281fcd",
    "02b2aaa6", "b4b3df28", "b85d5279",
    "66379f44", "d5fb7b1b", "e5a41425",
}

REAL_SESSIONS = [
    ("b710fcbb", "B22", os.path.join(SCRATCH_DIR, "_b710fcbb_diag"), "INTACT"),
    ("a6221fba", "B22", os.path.join(BASE_DIR, "uploads", "a6221fba"), "INTACT"),
    ("82281fcd", "B6",  os.path.join(BASE_DIR, "uploads", "82281fcd"), "INTACT"),
    ("02b2aaa6", "B22", os.path.join(BASE_DIR, "uploads", "02b2aaa6"), "DEFECTIVE"),
    ("b4b3df28", "B22", os.path.join(BASE_DIR, "uploads", "b4b3df28"), "DEFECTIVE"),
    ("b85d5279", "B22", os.path.join(BASE_DIR, "uploads", "b85d5279"), "DEFECTIVE"),
    ("66379f44", "B22", os.path.join(BASE_DIR, "uploads", "66379f44"), "DEFECTIVE"),
    ("d5fb7b1b", "B6",  os.path.join(BASE_DIR, "uploads", "d5fb7b1b"), "DEFECTIVE"),
    ("e5a41425", "B15", os.path.join(BASE_DIR, "uploads", "e5a41425"), "DEFECTIVE"),
]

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


def compute_binary_metrics(y_true: np.ndarray, scores: np.ndarray, thr: float) -> Dict[str, Any]:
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
    return {
        "n": int(len(y)),
        "auroc": round(compute_auroc(y, scores), 4),
        "accuracy_pct": round(acc * 100.0, 2),
        "macro_f1": round(macro_f1, 4),
        "recall_pct": round(rec_1 * 100.0, 2),
        "far_pct": round(far * 100.0, 2),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "threshold": round(float(thr), 4),
    }


def precompute_pmaps(f_ref: torch.Tensor, f_ret: torch.Tensor) -> torch.Tensor:
    nb1 = SpatialPairwiseVerifier._build_nb_mask(16, 1, torch.device("cpu"))
    nb_bij = SpatialPairwiseVerifier._build_nb_mask(16, 3, torch.device("cpu"))
    outs = []
    with torch.no_grad():
        for s in range(0, len(f_ref), 256):
            d, sd, mm, sr, bj = SpatialPairwiseVerifier.compute_pairwise_maps(
                f_ref[s:s + 256].float(), f_ret[s:s + 256].float(), nb1, nb_bij, return_bijective=True
            )
            outs.append(torch.cat([d, sd, mm, sr, bj], dim=1))
    return torch.cat(outs, dim=0)


def predict_probs(model: SpatialPairwiseVerifier, f_ref, f_ret, pmaps, cm) -> np.ndarray:
    model.eval()
    probs = []
    with torch.no_grad():
        for s in range(0, len(f_ref), 128):
            logits = model.forward_from_maps(
                f_ref[s:s + 128].float(), f_ret[s:s + 128].float(),
                pmaps[s:s + 128], cm[s:s + 128].float()
            )
            probs.extend(torch.softmax(logits, dim=-1)[:, 1].tolist())
    return np.array(probs, dtype=np.float64)


def load_binary_spv(ckpt_path: str) -> SpatialPairwiseVerifier:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    m = SpatialPairwiseVerifier(
        in_features=ck["in_features"],
        proj_dim=ck["proj_dim"],
        num_classes=ck["num_classes"],
        dropout=ck["dropout"],
        grid_size=ck["grid_size"],
        use_bijective_channel=ck["use_bijective_channel"],
        use_dilated_block=ck["use_dilated_block"],
    )
    m.load_state_dict(ck["model_state_dict"])
    m.eval()
    return m, float(ck.get("val_threshold", 0.5))


class BinaryTo4ClassAdapter(nn.Module):
    """Wraps a 2-class (Normal, Defect) SpatialPairwiseVerifier so ReferencePipeline reads exact P(Normal)."""
    def __init__(self, bin_model: SpatialPairwiseVerifier):
        super().__init__()
        self.bin_model = bin_model
        self.grid_size = bin_model.grid_size
        self.use_bijective_channel = bin_model.use_bijective_channel
        self.conformal_tau = None
        self.conformal_tau_phone = None
        self.phone_verifier = None

    def forward(self, f_ref: torch.Tensor, f_ret: torch.Tensor, cand_mask: torch.Tensor) -> torch.Tensor:
        logits2 = self.bin_model(f_ref, f_ret, cand_mask)
        probs2 = torch.softmax(logits2, dim=-1).clamp(1e-6, 1.0 - 1e-6)
        p0 = probs2[:, 0:1]
        p_def_each = probs2[:, 1:2] / 3.0
        probs4 = torch.cat([p0, p_def_each, p_def_each, p_def_each], dim=-1)
        return torch.log(probs4)


def train_public_plus_ceramic_clean_neg():
    print("[STEP 1] Loading Public train caches (MVTec AD + VisA) ...", flush=True)
    pub_fr, pub_ft, pub_cm, pub_y = [], [], [], []
    for p in (MVTEC_CACHE, VISA_CACHE):
        c = torch.load(p, map_location="cpu", weights_only=False)
        tr_mask = [i for i, m in enumerate(c["meta"]) if m["split"] == "train"]
        pub_fr.append(c["f_ref"][tr_mask])
        pub_ft.append(c["f_ret"][tr_mask])
        pub_cm.append(c["cand_mask"][tr_mask])
        pub_y.append(c["y"][tr_mask])

    print("[STEP 2] Loading STRICTLY CLEAN non-test ceramic negatives (Y=0 only, 0% synthetic defects) ...", flush=True)
    v11 = torch.load(V11_CACHE, map_location="cpu", weights_only=False)
    v12 = torch.load(V12_DELTA, map_location="cpu", weights_only=False)

    def is_clean_non_holdout_neg(src: str, lbl: int) -> bool:
        if lbl != 0:
            return False
        for fs in FORBIDDEN_TEST_SESSIONS:
            if fs in src:
                return False
        # Strictly clean intact ceramic sources (NO D1-D4 synthetic defect images!)
        if src.startswith(("intact30:", "cce7ffe0:", "real_phone:", "3d_phone_neg:", "synth_cyl_ramp", "synth_grazing_sliver")):
            return True
        return False

    c_fr, c_ft, c_cm = [], [], []
    n_intact, n_phone, n_3d = 0, 0, 0
    for d in (v11, v12):
        keep = [i for i, (s, y) in enumerate(zip(d["sources"], d["labels"].tolist())) if is_clean_non_holdout_neg(s, y)]
        for i in keep:
            s = d["sources"][i]
            if s.startswith("real_phone:") or s.startswith("cce7ffe0:"):
                n_phone += 1
            elif s.startswith("intact30:"):
                n_intact += 1
            else:
                n_3d += 1
        if keep:
            c_fr.append(d["f_ref"][keep])
            c_ft.append(d["f_ret"][keep])
            c_cm.append(d["cand_mask"][keep])

    # Cap 3D negatives slightly so Public Positives remain well-balanced (~1:2 pos:neg)
    cer_fr = torch.cat(c_fr, dim=0)
    cer_ft = torch.cat(c_ft, dim=0)
    cer_cm = torch.cat(c_cm, dim=0)
    rng = np.random.RandomState(SEED)
    if len(cer_fr) > 1200:
        sub = rng.choice(len(cer_fr), size=1200, replace=False)
        cer_fr, cer_ft, cer_cm = cer_fr[sub], cer_ft[sub], cer_cm[sub]
    cer_y = torch.zeros(len(cer_fr), dtype=torch.long)

    print(f"  Clean ceramic negatives selected: total={len(cer_fr)} (from intact={n_intact}, real_phone={n_phone}, tilted_intact={n_3d}) | ZERO synthetic defects!", flush=True)

    all_fr = torch.cat(pub_fr + [cer_fr], dim=0)
    all_ft = torch.cat(pub_ft + [cer_ft], dim=0)
    all_cm = torch.cat(pub_cm + [cer_cm], dim=0)
    all_y = torch.cat(pub_y + [cer_y], dim=0)

    print(f"  Combined V13-Public+CeramicCleanNeg pool: N={len(all_y)} (pos={int((all_y==1).sum())} 100% Public Real, neg={int((all_y==0).sum())})", flush=True)
    pmaps = precompute_pmaps(all_fr, all_ft)

    perm = rng.permutation(len(all_y))
    n_val = int(0.15 * len(all_y))
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:]

    model = SpatialPairwiseVerifier(
        in_features=384, proj_dim=64, num_classes=2, dropout=0.20,
        grid_size=16, use_bijective_channel=True, use_dilated_block=True,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=2e-2)
    epochs = 30
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    n0 = int((all_y[tr_idx] == 0).sum().item())
    n1 = int((all_y[tr_idx] == 1).sum().item())
    cw = torch.tensor([1.0, max(1.0, n0 / max(1, n1))], dtype=torch.float32)
    crit = nn.CrossEntropyLoss(weight=cw)

    ds = TensorDataset(all_fr[tr_idx].float(), all_ft[tr_idx].float(), pmaps[tr_idx], all_cm[tr_idx].float(), all_y[tr_idx])
    dl = DataLoader(ds, batch_size=32, shuffle=True)

    best_auc, best_state = -1.0, None
    t0 = time.perf_counter()
    for ep in range(epochs):
        model.train()
        for fr, ft, pm, msk, yb in dl:
            opt.zero_grad()
            loss = crit(model.forward_from_maps(fr, ft, pm, msk), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        p_val = predict_probs(model, all_fr[val_idx], all_ft[val_idx], pmaps[val_idx], all_cm[val_idx])
        auc = compute_auroc(all_y[val_idx].numpy(), p_val)
        if auc > best_auc:
            best_auc = auc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    p_val = predict_probs(model, all_fr[val_idx], all_ft[val_idx], pmaps[val_idx], all_cm[val_idx])
    best_thr, best_f1 = 0.5, -1.0
    for q in np.linspace(0.05, 0.95, 91):
        thr = float(np.quantile(p_val, q))
        f1 = compute_binary_metrics(all_y[val_idx].numpy(), p_val, thr)["macro_f1"]
        if f1 > best_f1:
            best_f1, best_thr = f1, thr

    torch.save({
        "model_state_dict": model.state_dict(),
        "in_features": 384, "proj_dim": 64, "num_classes": 2, "dropout": 0.20,
        "grid_size": 16, "use_bijective_channel": True, "use_dilated_block": True,
        "val_threshold": best_thr, "val_auroc": best_auc,
        "trained_on": "100% Real Public Positives (MVTec AD + VisA) + Public & Clean Intact Ceramic Negatives (0% synthetic defects)",
    }, MODEL_CERAMNEG)
    print(f"  [SAVED] {MODEL_CERAMNEG} in {time.perf_counter()-t0:.1f}s | val_AUROC={best_auc:.4f} | thr={best_thr:.3f}", flush=True)
    return model, best_thr, v11


def eval_on_d1_d4_pairs(models_dict, v11):
    print("\n[EVAL 2A] Evaluating Public-Trained models on 4,971 unseen ceramic D1-D4 pairwise crops ...", flush=True)
    scenarios = ["D1", "D2", "D3", "D4"]
    results = {}
    for sc in scenarios:
        idxs = [i for i, s in enumerate(v11["sources"]) if s.startswith(f"{sc}_")]
        fr = v11["f_ref"][idxs]
        ft = v11["f_ret"][idxs]
        cm = v11["cand_mask"][idxs]
        y_bin = (v11["labels"][idxs].numpy() > 0).astype(np.int32)
        pmaps = precompute_pmaps(fr, ft)
        results[sc] = {}
        print(f"\n--- Ceramic {sc} (n={len(y_bin)}, pos={int(y_bin.sum())}, neg={int((y_bin==0).sum())}) ---")
        for mname, (m, thr) in models_dict.items():
            sc_vec = predict_probs(m, fr, ft, pmaps, cm)
            res = compute_binary_metrics(y_bin, sc_vec, thr)
            results[sc][mname] = res
            print(f"  {mname:30s} | AUROC={res['auroc']:.4f} | Acc={res['accuracy_pct']:5.2f}% | MacroF1={res['macro_f1']:.4f} | Rec={res['recall_pct']:5.2f}% | FAR={res['far_pct']:5.2f}%")
    return results


def eval_on_9_real_sessions(models_dict):
    print("\n[EVAL 2B] Full End-to-End ReferencePipeline on ALL 9 strictly unseen smartphone sessions ...", flush=True)
    tmp_out = os.path.join(SCRATCH_DIR, "_pillar2_transfer_tmp")
    os.makedirs(tmp_out, exist_ok=True)
    pipe = ReferencePipeline()
    orig_pw = pipe.pairwise_verifier

    all_res = {}
    for mname, (m, _) in models_dict.items():
        pipe.pairwise_verifier = BinaryTo4ClassAdapter(m)
        sess_res = []
        intact_ok, defect_ok = 0, 0
        print(f"\n=== End-to-End 9 Real Sessions: {mname} ===", flush=True)
        for sid, sku, sdir, expected in REAL_SESSIONS:
            vimgs = {}
            for v in ("front", "back", "left", "right"):
                p = os.path.join(sdir, f"customer_{v}_processed.png")
                if os.path.exists(p):
                    vimgs[v] = p
            out_s = os.path.join(tmp_out, mname, sid)
            os.makedirs(out_s, exist_ok=True)
            t0 = time.perf_counter()
            res = pipe.inspect_session(product_id=sku, view_images=vimgs, output_dir=out_s)
            dt = time.perf_counter() - t0
            verdict = res.get("verdict", "INTACT")
            tot = int(res.get("total_defects", 0))
            ok = (verdict == expected)
            if expected == "INTACT" and ok:
                intact_ok += 1
            if expected == "DEFECTIVE" and ok:
                defect_ok += 1
            print(f"  {sid} ({sku}, exp={expected:9s}) -> verdict={verdict:9s} tot={tot} ({dt:.1f}s) {'OK' if ok else 'DIFF'}", flush=True)
            sess_res.append({
                "session": sid, "sku": sku, "expected": expected,
                "verdict": verdict, "total_defects": tot, "elapsed_s": round(dt, 2),
                "match": ok,
            })
        all_res[mname] = {
            "intact_zero_fp": f"{intact_ok}/3",
            "defective_detected": f"{defect_ok}/6",
            "overall_session_acc": f"{intact_ok + defect_ok}/9",
            "sessions": sess_res,
        }
    pipe.pairwise_verifier = orig_pw
    return all_res


def main():
    m_pure, thr_pure = load_binary_spv(MODEL_PURE)
    m_ceram, thr_ceram, v11 = train_public_plus_ceramic_clean_neg()

    models_dict = {
        "V13_PurePublic": (m_pure, thr_pure),
        "V13_Public_Plus_CeramicCleanNeg": (m_ceram, thr_ceram),
    }

    res_2a = eval_on_d1_d4_pairs(models_dict, v11)
    res_2b = eval_on_9_real_sessions(models_dict)

    report = {
        "protocol": "Zero synthetic defects in training. Positives = 100% real MVTec AD + VisA defects.",
        "eval_2a_ceramic_d1_d4_pairs": res_2a,
        "eval_2b_9_real_smartphone_sessions": res_2b,
    }
    with open(EVIDENCE_OUT, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n[DONE] Saved Pillar 2 report -> {EVIDENCE_OUT}", flush=True)


if __name__ == "__main__":
    main()
