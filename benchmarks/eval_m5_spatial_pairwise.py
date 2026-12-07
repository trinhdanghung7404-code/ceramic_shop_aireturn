"""
benchmarks/eval_m5_spatial_pairwise.py
======================================
Evaluate the CURRENT M5 model (DINOv2 ViT-S/14 + SpatialPairwiseVerifier)
on the exact same 5 benchmark scenarios (D1-D5, 912 samples/scenario, 4,560 total)
defined in benchmarks/common_eval.py.

Uses models/spatial_pairwise_verifier.pt directly (no extra hand-crafted Glare Gate,
pure apples-to-apples comparison against M1-M4).
"""

import os
import sys
import time
import cv2
import torch
import numpy as np
from torchvision import transforms

BENCHMARK_ROOT = r"E:\Ceramic_Defect_Benchmark"
CACHE_DIR = os.path.join(BENCHMARK_ROOT, "cache")
os.environ["TORCH_HOME"] = os.path.join(CACHE_DIR, "torch")
os.environ["HF_HOME"] = os.path.join(CACHE_DIR, "huggingface")
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(current_dir)
sys.path.insert(0, current_dir)
sys.path.insert(0, root_dir)

from common_eval import (
    load_scenario_ground_truth,
    extract_eval_patches_for_item,
    compute_comprehensive_metrics,
    print_model_academic_report,
    save_benchmark_result,
    SCENARIO_NAMES,
)
from core.classifier import SpatialPairwiseVerifier


def get_dinov2_backbone(device: torch.device):
    hub_dir = torch.hub.get_dir()
    cached_repo = os.path.join(hub_dir, "facebookresearch_dinov2_main")
    if os.path.exists(cached_repo):
        backbone = torch.hub.load(cached_repo, "dinov2_vits14", source="local")
    else:
        backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", skip_validation=True)
    backbone.eval().to(device)
    for p in backbone.parameters():
        p.requires_grad = False
    return backbone


def resolve_ref_path(ref_path: str) -> str:
    if os.path.exists(ref_path):
        return ref_path
    alias = {
        "truoc_nb.png": "front.png",
        "sau_nb.png": "back.png",
        "trai_nb.png": "left.png",
        "phai_nb.png": "right.png",
        "truoc.png": "front.png",
        "sau.png": "back.png",
        "trai.png": "left.png",
        "phai.png": "right.png",
    }
    base = os.path.basename(ref_path).lower()
    if base in alias:
        cand = os.path.join(os.path.dirname(ref_path), alias[base])
        if os.path.exists(cand):
            return cand
    return ref_path


def run_benchmark():
    print("=" * 80)
    print(" BẮT ĐẦU ĐÁNH GIÁ M5 HIỆN TẠI: DINOv2 + SpatialPairwiseVerifier (D1 -> D5)")
    print("=" * 80)

    device = torch.device("cpu")
    backbone = get_dinov2_backbone(device)

    pw_path = os.path.join(root_dir, "models", "spatial_pairwise_verifier.pt")
    pw_model = SpatialPairwiseVerifier.from_checkpoint(pw_path, device=str(device))
    pw_model.eval()
    g_sz = int(pw_model.grid_size)  # 16
    trainable_params = sum(p.numel() for p in pw_model.parameters())
    print(f"[MODEL] Loaded {pw_path} | grid={g_sz}x{g_sz} | params={trainable_params:,}", flush=True)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    scenario_metrics = {}
    cached_ref_features = {}
    cached_ref_alphas = {}
    cached_ref_rgbs = {}

    for sc_id in ["D1", "D2", "D3", "D4", "D5"]:
        t_sc = time.perf_counter()
        print(f"\n[TIẾN TRÌNH] Đang đánh giá trên kịch bản {SCENARIO_NAMES[sc_id]}...", flush=True)
        records = load_scenario_ground_truth(sc_id)

        y_true, y_pred, latencies = [], [], []

        for item in records:
            test_path = item["image_path"]
            ref_path = resolve_ref_path(item["reference_image_path"])
            if not (os.path.exists(test_path) and os.path.exists(ref_path)):
                continue

            if ref_path not in cached_ref_features:
                im_ref = cv2.imread(ref_path, cv2.IMREAD_UNCHANGED)
                if im_ref is None:
                    continue
                if im_ref.ndim == 3 and im_ref.shape[2] == 4:
                    alpha = cv2.resize(im_ref[:, :, 3], (448, 448))
                    rgb = cv2.resize(cv2.cvtColor(im_ref[:, :, :3], cv2.COLOR_BGR2RGB), (448, 448))
                else:
                    rgb = cv2.resize(cv2.cvtColor(im_ref, cv2.COLOR_BGR2RGB), (448, 448))
                    alpha = np.ones((448, 448), dtype=np.uint8) * 255
                cached_ref_alphas[ref_path] = alpha
                cached_ref_rgbs[ref_path] = rgb
                r_tensor = transform(rgb).unsqueeze(0).to(device)
                with torch.no_grad():
                    f_r = backbone.get_intermediate_layers(r_tensor, n=1)[0].squeeze(0)
                    f_r = f_r / f_r.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                    cached_ref_features[ref_path] = f_r.view(32, 32, -1)

            ref_grid = cached_ref_features[ref_path]
            ref_alpha_448 = cached_ref_alphas[ref_path]
            ref_rgb = cached_ref_rgbs[ref_path]

            im_test = cv2.imread(test_path)
            if im_test is None:
                continue
            test_rgb = cv2.resize(cv2.cvtColor(im_test, cv2.COLOR_BGR2RGB), (448, 448))
            samples = extract_eval_patches_for_item(item, test_rgb, ref_rgb, ref_alpha_448, target_size=448, patch_size=14)

            t_tensor = transform(test_rgb).unsqueeze(0).to(device)
            with torch.no_grad():
                f_t = backbone.get_intermediate_layers(t_tensor, n=1)[0].squeeze(0)
                f_t = f_t / f_t.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                test_grid = f_t.view(32, 32, -1)

                for s in samples:
                    bx, by, bw, bh = s["bbox_448"]
                    cx, cy = s["center_xy"]
                    gcx = max(0, min(31, cx // 14))
                    gcy = max(0, min(31, cy // 14))

                    gx0 = max(0, min(32 - g_sz, gcx - g_sz // 2))
                    gy0 = max(0, min(32 - g_sz, gcy - g_sz // 2))

                    f_ref_sub = ref_grid[gy0:gy0 + g_sz, gx0:gx0 + g_sz, :].unsqueeze(0)
                    f_ret_sub = test_grid[gy0:gy0 + g_sz, gx0:gx0 + g_sz, :].unsqueeze(0)

                    tx1 = max(0, min(g_sz - 1, (bx // 14) - gx0))
                    tx2 = max(tx1, min(g_sz - 1, ((bx + bw) // 14) - gx0))
                    ty1 = max(0, min(g_sz - 1, (by // 14) - gy0))
                    ty2 = max(ty1, min(g_sz - 1, ((by + bh) // 14) - gy0))

                    cand_mask = torch.zeros((1, 1, g_sz, g_sz), device=device, dtype=f_ret_sub.dtype)
                    cand_mask[0, 0, ty1:ty2 + 1, tx1:tx2 + 1] = 1.0

                    t0 = time.perf_counter()
                    logits = pw_model(f_ref_sub, f_ret_sub, cand_mask)
                    pred = int(torch.argmax(logits, dim=-1).item())
                    lat_ms = (time.perf_counter() - t0) * 1000.0

                    y_true.append(s["true_label"])
                    y_pred.append(pred)
                    latencies.append(lat_ms)

        metrics = compute_comprehensive_metrics(y_true, y_pred, latencies)
        scenario_metrics[sc_id] = metrics
        print(
            f"  -> {sc_id} ({time.perf_counter()-t_sc:.1f}s): Acc={metrics['accuracy']*100:.2f}%, "
            f"F1={metrics['macro_f1']:.4f}, FAR={metrics['false_alarm_rate']:.2f}%, "
            f"Lat={metrics['avg_latency_ms']:.2f}ms",
            flush=True,
        )

    print_model_academic_report(
        model_id="M5",
        model_name="DINOv2 + SpatialPairwiseVerifier (Đề xuất)",
        feature_space="Lưới song ánh 16x16 DINOv2 (384-d)",
        classifier_arch="SpatialPairwiseVerifier (Shift-Tolerant + Bijective CNN)",
        trainable_layers=4,
        trainable_params=trainable_params,
        optimizer_lr="AdamW",
        epochs="Trained",
        weights_size_str="~84.19 MB (Backbone) + 0.47 MB (Verifier)",
        scenario_metrics=scenario_metrics,
    )

    payload = {
        "model_id": "M5",
        "model_name": "DINOv2 + SpatialPairwiseVerifier (Đề xuất)",
        "feature_space": "Lưới song ánh 16x16 DINOv2 384-d",
        "trainable_params": trainable_params,
        "weights_size_mb": 84.66,
        "scenario_metrics": scenario_metrics,
    }
    save_benchmark_result("m5_spatial_pairwise", payload)


if __name__ == "__main__":
    run_benchmark()
