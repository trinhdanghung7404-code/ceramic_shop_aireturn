import os
import sys
import time
import json
import cv2
import torch
import numpy as np
from torchvision import transforms

# 1. BẢO VỆ Ổ C: Ép toàn bộ cache PyTorch & HuggingFace sang ổ E:
BENCHMARK_ROOT = r"E:\Ceramic_Defect_Benchmark"
CACHE_DIR = os.path.join(BENCHMARK_ROOT, "cache")
os.environ["TORCH_HOME"] = os.path.join(CACHE_DIR, "torch")
os.environ["HF_HOME"] = os.path.join(CACHE_DIR, "huggingface")
os.environ["TRANSFORMERS_CACHE"] = os.path.join(CACHE_DIR, "huggingface", "hub")

sys.stdout.reconfigure(encoding='utf-8')

BASE_DIR = r"C:\Users\Admin\Documents\Module4_AIReturn"
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)
if os.path.join(BASE_DIR, "benchmarks") not in sys.path:
    sys.path.insert(0, os.path.join(BASE_DIR, "benchmarks"))

from common_eval import (
    load_scenario_ground_truth,
    extract_eval_patches_for_item,
    compute_comprehensive_metrics,
    print_model_academic_report,
    save_benchmark_result,
    SCENARIO_NAMES
)
from benchmarks.eval_m5_proposed_cdmlp import get_dinov2_backbone, check_photometric_glare
from core.classifier import CeramicDefectHead

def resolve_ref_path(old_path: str) -> str:
    if os.path.exists(old_path):
        return old_path
    dirname = os.path.dirname(old_path)
    basename = os.path.basename(old_path)
    mapping = {
        "truoc_nb.png": "front.png",
        "sau_nb.png": "back.png",
        "trai_nb.png": "left.png",
        "phai_nb.png": "right.png",
        "truoc.png": "front.png",
        "sau.png": "back.png",
        "trai.png": "left.png",
        "phai.png": "right.png"
    }
    if basename in mapping:
        cand = os.path.join(dirname, mapping[basename])
        if os.path.exists(cand):
            return cand
    return old_path

def run_benchmark():
    print("=" * 80)
    print(" KIỂM ĐỊNH TOÀN DIỆN MÔ HÌNH M5 (CD-MLP) TRÊN BENCHMARK Ổ E: (D1 -> D5)")
    print("=" * 80)

    device = torch.device("cpu")
    print("[INIT] Loading DINOv2 backbone from cache...")
    backbone = get_dinov2_backbone(device)

    weights_path = os.path.join(BASE_DIR, "models", "defect_head.pt")
    if not os.path.exists(weights_path):
        weights_path = os.path.join(BASE_DIR, "training", "defect_head.pt")

    print(f"[MODEL] Đang nạp trọng số CD-MLP từ: {weights_path}")
    mlp_head = CeramicDefectHead(in_features=384, num_classes=4, dropout=0.2).to(device)
    mlp_head.load_weights(weights_path, device="cpu")
    mlp_head.eval()

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    scenario_metrics = {}
    cached_ref_features = {}
    cached_ref_alphas = {}
    cached_ref_rgbs = {}

    for sc_id in ["D1", "D2", "D3", "D4", "D5"]:
        print(f"\n[TIẾN TRÌNH] Đang đánh giá trên kịch bản {SCENARIO_NAMES[sc_id]}...", flush=True)
        records = load_scenario_ground_truth(sc_id)

        y_true = []
        y_pred = []
        latencies = []
        n_processed = 0

        t_start_sc = time.time()
        for idx_item, item in enumerate(records, 1):
            test_path = item["image_path"]
            raw_ref_path = item["reference_image_path"]
            ref_path = resolve_ref_path(raw_ref_path)

            if not (os.path.exists(test_path) and os.path.exists(ref_path)):
                continue

            # Cache đặc trưng ảnh tham chiếu
            if ref_path not in cached_ref_features:
                im_ref = cv2.imread(ref_path, cv2.IMREAD_UNCHANGED)
                if im_ref is not None:
                    if len(im_ref.shape) == 3 and im_ref.shape[2] == 4:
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
                        cached_ref_features[ref_path] = f_r / (f_r.norm(dim=-1, keepdim=True) + 1e-6)
                else:
                    continue

            ref_feats = cached_ref_features[ref_path]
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
                f_t = f_t / (f_t.norm(dim=-1, keepdim=True) + 1e-6)

                for s in samples:
                    p_idx = s["patch_idx"]
                    bx, by, bw, bh = s["bbox_448"]
                    y1 = max(0, by)
                    y2 = min(448, by + bh)
                    x1 = max(0, bx)
                    x2 = min(448, bx + bw)

                    t0 = time.perf_counter()

                    patch_test = test_rgb[y1:y2, x1:x2] if (y2 > y1 and x2 > x1) else None
                    if patch_test is not None and check_photometric_glare(patch_test):
                        pred = 0
                    else:
                        delta_f = torch.abs(f_t[p_idx] - ref_feats[p_idx]).unsqueeze(0)
                        logits = mlp_head(delta_f)
                        pred = int(torch.argmax(logits, dim=-1).item())

                    lat_ms = (time.perf_counter() - t0) * 1000.0

                    y_true.append(s["true_label"])
                    y_pred.append(pred)
                    latencies.append(lat_ms)
                    
            n_processed += 1
            if n_processed % 100 == 0:
                print(f"    [{sc_id}] Đã xử lý {n_processed}/{len(records)} mẫu... ({time.time() - t_start_sc:.1f}s)", flush=True)

        metrics = compute_comprehensive_metrics(y_true, y_pred, latencies)
        scenario_metrics[sc_id] = metrics
        print(f"  -> {sc_id} Hoàn tất ({n_processed} ảnh): Accuracy = {metrics['accuracy']*100:.2f}%, F1 = {metrics['macro_f1']:.4f}, FAR = {metrics['false_alarm_rate']:.2f}%, Latency = {metrics['avg_latency_ms']:.2f}ms", flush=True)

    print_model_academic_report(
        model_id="M5",
        model_name="DINOv2 + Photometric Glare Gate + CD-MLP (Đề xuất)",
        feature_space="Vi sai đặc trưng Delta f (384-d)",
        classifier_arch="Bottleneck CD-MLP (384 -> 128 -> 32 -> 4)",
        trainable_layers=3,
        trainable_params=53860,
        optimizer_lr="AdamW + Cosine Decay (lr=1e-3)",
        epochs="25",
        weights_size_str="~84.2 MB (Backbone) + 0.21 MB (Head)",
        scenario_metrics=scenario_metrics
    )

    payload = {
        "model_id": "M5",
        "model_name": "DINOv2 + CD-MLP (Đề xuất)",
        "feature_space": "Vi sai DINOv2 384-d",
        "trainable_params": 53860,
        "weights_size_mb": 84.41,
        "scenario_metrics": scenario_metrics
    }
    save_benchmark_result("m5_proposed_cdmlp", payload)
    print("\n[XONG] Toàn bộ quá trình kiểm định trên E:\\Ceramic_Defect_Benchmark đã hoàn tất!")

if __name__ == "__main__":
    run_benchmark()
