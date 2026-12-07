"""
training/build_public_benchmark_cache.py
========================================
Builds a leak-free, aligned pairwise benchmark cache on E:\\Public_Defect_Datasets\\cache\\
from identical-instance public object categories:
  - MVTec AD (CVPR 2019): bottle [100% UNSEEN HELD-OUT], capsule, pill, metal_nut, transistor, toothbrush
  - VisA (ECCV 2022, if extracted): candle, capsules, chewinggum [100% UNSEEN HELD-OUT or added]

Every sample is a REAL physical object pair (ref_good, ret_img) with:
  - f_ref, f_ret: (16, 16, 384) L2-normalized DINOv2 ViT-S/14 patch feature grids
  - cand_mask: (1, 16, 16) binary candidate mask aligned to core/pipeline.py crop geometry
  - y: 0 (Normal / defect-free) or 1 (Real physical defect)
  - ret_crop_rgb, ref_crop_rgb (112x112 uint8) for held-out test benchmarking of M1-M5
  - metadata (dataset, category, split, defect_type, image_path)

STRICT ZERO-LEAKAGE RULES:
  - MVTec AD `bottle` is 100% UNSEEN in training (every official test image evaluated zero-shot!).
  - For training categories (capsule, pill, metal_nut, transistor, toothbrush):
      * defect images split deterministically 60% train / 40% held-out test (by sorted filename).
      * normal train images come strictly from `train/good`; normal test images come strictly from `test/good`.
      * reference image `ref` is ALWAYS a different `train/good` image (never identical to `ret`).
"""

import glob
import json
import os
import random
import sys
import time
from typing import Any, Dict, List, Tuple

os.environ["TORCH_HOME"] = r"E:\Ceramic_Defect_Benchmark\cache\torch"
os.environ["HF_HOME"] = r"E:\Ceramic_Defect_Benchmark\cache\huggingface"

import cv2
import numpy as np
import torch
from torchvision import transforms

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

PUBLIC_ROOT = r"E:\Public_Defect_Datasets"
MVTEC_ROOT = os.path.join(PUBLIC_ROOT, "mvtec_ad")
VISA_ROOT = os.path.join(PUBLIC_ROOT, "visa")
CACHE_DIR = os.path.join(PUBLIC_ROOT, "cache")
os.makedirs(CACHE_DIR, exist_ok=True)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

UNSEEN_MVTEC_CATS = {"bottle"}
TRAIN_MVTEC_CATS = ["capsule", "pill", "metal_nut", "transistor", "toothbrush"]


def load_dinov2():
    hub_dir = torch.hub.get_dir()
    cached_repo = os.path.join(hub_dir, "facebookresearch_dinov2_main")
    if os.path.exists(cached_repo):
        model = torch.hub.load(cached_repo, "dinov2_vits14", source="local")
    else:
        model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", skip_validation=True)
    model.eval().to("cpu")
    for p in model.parameters():
        p.requires_grad = False
    return model


def align_ref_to_ret(ref_bgr: np.ndarray, ret_bgr: np.ndarray, allow_rotation: bool = False) -> np.ndarray:
    """Align ref_bgr onto ret_bgr using SIFT+RANSAC affine (matching Tầng 2). Fallback to ref_bgr."""
    if not allow_rotation:
        # MVTec bottle/capsule/pill/transistor/toothbrush are captured in fixed aligned poses;
        # gentle ECC/SIFT only if enough reliable inliers.
        pass
    h, w = ret_bgr.shape[:2]
    if ref_bgr.shape[:2] != (h, w):
        ref_bgr = cv2.resize(ref_bgr, (w, h), interpolation=cv2.INTER_AREA)

    g_ref = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY)
    g_ret = cv2.cvtColor(ret_bgr, cv2.COLOR_BGR2GRAY)
    sift = cv2.SIFT_create(nfeatures=800)
    kp1, des1 = sift.detectAndCompute(g_ref, None)
    kp2, des2 = sift.detectAndCompute(g_ret, None)
    if des1 is None or des2 is None or len(kp1) < 12 or len(kp2) < 12:
        return ref_bgr

    bf = cv2.BFMatcher(cv2.NORM_L2)
    matches = bf.knnMatch(des1, des2, k=2)
    good = [m for m, n in matches if len((m, n)) == 2 and m.distance < 0.72 * n.distance]
    if len(good) < 10:
        return ref_bgr

    pts1 = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    pts2 = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    M, inliers = cv2.estimateAffinePartial2D(pts1, pts2, method=cv2.RANSAC, ransacReprojThreshold=4.0)
    if M is None or inliers is None or int(inliers.sum()) < 10:
        return ref_bgr

    scale = float(np.hypot(M[0, 0], M[0, 1]))
    if not (0.88 <= scale <= 1.12):
        return ref_bgr
    angle_deg = abs(float(np.degrees(np.arctan2(M[1, 0], M[0, 0]))))
    if (not allow_rotation) and angle_deg > 15.0:
        return ref_bgr

    warped = cv2.warpAffine(ref_bgr, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return warped


def apply_phone_augment(img_bgr: np.ndarray, rng: random.Random) -> np.ndarray:
    """Mild handheld capture perturbation (small rotation, shift, gamma/brightness, slight glare)."""
    h, w = img_bgr.shape[:2]
    ang = rng.uniform(-4.5, 4.5)
    tx = rng.uniform(-6.0, 6.0)
    ty = rng.uniform(-6.0, 6.0)
    sc = rng.uniform(0.97, 1.03)
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), ang, sc)
    M[0, 2] += tx
    M[1, 2] += ty
    out = cv2.warpAffine(img_bgr, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    gamma = rng.uniform(0.82, 1.22)
    lut = np.array([((i / 255.0) ** gamma) * 255.0 for i in range(256)], dtype=np.uint8)
    out = cv2.LUT(out, lut)

    if rng.random() < 0.35:
        # Mild JPEG compression artifact
        q = rng.randint(68, 88)
        ok, enc = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if ok:
            out = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return out


def extract_crop_and_mask(
    ret_bgr: np.ndarray,
    ref_bgr: np.ndarray,
    bbox: Tuple[int, int, int, int],
    g_sz: int = 16,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Identical crop & 16x16 mask geometry to core/pipeline.py lines 712-744."""
    h_img, w_img = ret_bgr.shape[:2]
    x, y, w, h = bbox
    cx = x + w / 2.0
    cy = y + h / 2.0
    side = int(np.clip(round(max(w, h) * 2.5), 96, 384))
    side = min(side, min(h_img, w_img))
    half = side // 2
    x1 = max(0, min(w_img - side, int(round(cx)) - half))
    y1 = max(0, min(h_img - side, int(round(cy)) - half))
    x2 = min(w_img, x1 + side)
    y2 = min(h_img, y1 + side)
    cw, ch = max(1, x2 - x1), max(1, y2 - y1)

    crop_px = g_sz * 14  # 224
    ret_rgb = cv2.cvtColor(cv2.resize(ret_bgr[y1:y2, x1:x2], (crop_px, crop_px), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    ref_rgb = cv2.cvtColor(cv2.resize(ref_bgr[y1:y2, x1:x2], (crop_px, crop_px), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)

    tx1 = max(0, min(g_sz - 1, int((x - x1) * float(g_sz) / float(cw))))
    tx2 = max(tx1, min(g_sz - 1, int((x + w - x1) * float(g_sz) / float(cw))))
    ty1 = max(0, min(g_sz - 1, int((y - y1) * float(g_sz) / float(ch))))
    ty2 = max(ty1, min(g_sz - 1, int((y + h - y1) * float(g_sz) / float(ch))))

    cm = np.zeros((1, g_sz, g_sz), dtype=np.float32)
    cm[0, ty1:ty2 + 1, tx1:tx2 + 1] = 1.0
    return ret_rgb, ref_rgb, cm


def get_mask_bboxes(mask_path: str, img_shape: Tuple[int, int]) -> List[Tuple[int, int, int, int]]:
    h_img, w_img = img_shape
    m = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if m is None:
        return []
    if m.shape[:2] != (h_img, w_img):
        m = cv2.resize(m, (w_img, h_img), interpolation=cv2.INTER_NEAREST)
    _, mb = cv2.threshold(m, 127, 255, cv2.THRESH_BINARY)
    num, _, stats, _ = cv2.connectedComponentsWithStats(mb, connectivity=8)
    boxes = []
    for k in range(1, num):
        area = int(stats[k, cv2.CC_STAT_AREA])
        if area < 12:
            continue
        x = int(stats[k, cv2.CC_STAT_LEFT])
        y = int(stats[k, cv2.CC_STAT_TOP])
        w = int(stats[k, cv2.CC_STAT_WIDTH])
        h = int(stats[k, cv2.CC_STAT_HEIGHT])
        boxes.append((area, (x, y, w, h)))
    if not boxes:
        ys, xs = np.where(mb > 0)
        if len(xs) > 0:
            x1, x2 = int(xs.min()), int(xs.max())
            y1, y2 = int(ys.min()), int(ys.max())
            return [(x1, y1, max(4, x2 - x1 + 1), max(4, y2 - y1 + 1))]
        return []
    # Keep up to 2 largest defect components per defective image
    boxes.sort(key=lambda t: -t[0])
    return [b for _, b in boxes[:2]]


def sample_normal_bbox(img_bgr: np.ndarray, rng: random.Random) -> Tuple[int, int, int, int]:
    """Sample a plausible object-interior box matching defect scales."""
    h, w = img_bgr.shape[:2]
    bw = rng.randint(max(24, w // 18), max(48, w // 5))
    bh = rng.randint(max(24, h // 18), max(48, h // 5))
    # Stay in central 60% where the object sits
    x1 = rng.randint(int(w * 0.20), max(int(w * 0.20), int(w * 0.80) - bw))
    y1 = rng.randint(int(h * 0.20), max(int(h * 0.20), int(h * 0.80) - bh))
    return (x1, y1, bw, bh)


def collect_mvtec_pairs() -> List[Dict[str, Any]]:
    rng = random.Random(SEED)
    records = []
    all_cats = sorted(list(UNSEEN_MVTEC_CATS) + TRAIN_MVTEC_CATS)

    for cat in all_cats:
        cdir = os.path.join(MVTEC_ROOT, cat)
        if not os.path.isdir(cdir):
            print(f"[SKIP] Missing {cdir}")
            continue
        train_goods = sorted(glob.glob(os.path.join(cdir, "train", "good", "*.png")))
        test_goods = sorted(glob.glob(os.path.join(cdir, "test", "good", "*.png")))
        if len(train_goods) < 5:
            continue

        # Canonical reference pool: first 15 train/good images (never used as ret in train)
        ref_pool = train_goods[:15]
        ret_train_goods = train_goods[15:]
        allow_rot = (cat == "metal_nut")
        is_unseen = (cat in UNSEEN_MVTEC_CATS)

        # 1. Defect images
        test_dir = os.path.join(cdir, "test")
        gt_dir = os.path.join(cdir, "ground_truth")
        dtypes = sorted([d for d in os.listdir(test_dir) if d != "good" and os.path.isdir(os.path.join(test_dir, d))])

        for dt in dtypes:
            def_imgs = sorted(glob.glob(os.path.join(test_dir, dt, "*.png")))
            for idx, ipath in enumerate(def_imgs):
                stem = os.path.splitext(os.path.basename(ipath))[0]
                mpath = os.path.join(gt_dir, dt, f"{stem}_mask.png")
                if not os.path.exists(mpath):
                    continue
                if is_unseen:
                    split = "test_unseen"
                else:
                    # Deterministic 60% train / 40% held-out test by image
                    split = "train" if (idx % 5) in (0, 1, 2) else "test_indomain"

                ref_p = ref_pool[idx % len(ref_pool)]
                records.append({
                    "dataset": "mvtec_ad",
                    "category": cat,
                    "split": split,
                    "defect_type": dt,
                    "y": 1,
                    "ret_path": ipath,
                    "ref_path": ref_p,
                    "mask_path": mpath,
                    "allow_rot": allow_rot,
                    "augment": False,
                })
                # For training split only, add 1 phone-augmented real-defect pair
                if split == "train":
                    ref_p2 = ref_pool[(idx + 7) % len(ref_pool)]
                    records.append({
                        "dataset": "mvtec_ad",
                        "category": cat,
                        "split": split,
                        "defect_type": dt,
                        "y": 1,
                        "ret_path": ipath,
                        "ref_path": ref_p2,
                        "mask_path": mpath,
                        "allow_rot": allow_rot,
                        "augment": True,
                    })

        # 2. Normal test images (strictly from test/good, 2 crops each to match balanced evaluation)
        for idx, gpath in enumerate(test_goods):
            split = "test_unseen" if is_unseen else "test_indomain"
            n_crops = 3 if is_unseen else 2
            for k in range(n_crops):
                ref_p = ref_pool[(idx + k * 3) % len(ref_pool)]
                records.append({
                    "dataset": "mvtec_ad",
                    "category": cat,
                    "split": split,
                    "defect_type": "good",
                    "y": 0,
                    "ret_path": gpath,
                    "ref_path": ref_p,
                    "mask_path": None,
                    "allow_rot": allow_rot,
                    "augment": False,
                })

        # 3. Normal train images (strictly from train/good[15:], ONLY for non-unseen cats)
        if not is_unseen:
            # Cap per category to ~140 clean + 80 phone-augmented negatives for balanced training
            rng.shuffle(ret_train_goods)
            chosen_goods = ret_train_goods[:110]
            for idx, gpath in enumerate(chosen_goods):
                ref_p = ref_pool[idx % len(ref_pool)]
                records.append({
                    "dataset": "mvtec_ad",
                    "category": cat,
                    "split": "train",
                    "defect_type": "good",
                    "y": 0,
                    "ret_path": gpath,
                    "ref_path": ref_p,
                    "mask_path": None,
                    "allow_rot": allow_rot,
                    "augment": False,
                })
                if idx < 70:
                    ref_p2 = ref_pool[(idx + 5) % len(ref_pool)]
                    records.append({
                        "dataset": "mvtec_ad",
                        "category": cat,
                        "split": "train",
                        "defect_type": "good",
                        "y": 0,
                        "ret_path": gpath,
                        "ref_path": ref_p2,
                        "mask_path": None,
                        "allow_rot": allow_rot,
                        "augment": True,
                    })

    return records


def build_cache():
    t0 = time.perf_counter()
    print("[STEP 1] Collecting leak-free MVTec AD identical-instance pairs ...", flush=True)
    raw_recs = collect_mvtec_pairs()

    from collections import Counter
    print("Raw record counts by (split, y):", dict(Counter((r["split"], r["y"]) for r in raw_recs)), flush=True)

    print("[STEP 2] Loading frozen DINOv2 ViT-S/14 backbone ...", flush=True)
    backbone = load_dinov2()
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    rng = random.Random(SEED + 100)
    img_cache: Dict[str, np.ndarray] = {}

    def read_bgr(p: str) -> np.ndarray:
        if p not in img_cache:
            im = cv2.imread(p)
            if len(img_cache) > 400:
                img_cache.clear()
            img_cache[p] = im
        return img_cache[p]

    # Prepare crops first, then batch DINOv2 forward passes (batch_size=32 -> very fast on CPU!)
    items: List[Dict[str, Any]] = []
    for r in raw_recs:
        ret_im = read_bgr(r["ret_path"])
        ref_im = read_bgr(r["ref_path"])
        if ret_im is None or ref_im is None:
            continue

        if r["y"] == 1:
            bboxes = get_mask_bboxes(r["mask_path"], ret_im.shape[:2])
            if not bboxes:
                continue
            # Use primary defect component (up to 1 for test so 1 image = 1 primary sample, up to 2 for train)
            use_boxes = bboxes[:2] if r["split"] == "train" else bboxes[:1]
        else:
            use_boxes = [sample_normal_bbox(ret_im, rng)]

        ret_work = apply_phone_augment(ret_im, rng) if r["augment"] else ret_im
        ref_aligned = align_ref_to_ret(ref_im, ret_work, allow_rotation=r["allow_rot"])

        for bb in use_boxes:
            ret_rgb, ref_rgb, cm = extract_crop_and_mask(ret_work, ref_aligned, bb, g_sz=16)
            save_rgb = (r["split"] != "train")
            items.append({
                "meta": {
                    "dataset": r["dataset"],
                    "category": r["category"],
                    "split": r["split"],
                    "defect_type": r["defect_type"],
                    "y": r["y"],
                    "ret_path": r["ret_path"],
                    "augment": r["augment"],
                },
                "ret_rgb": ret_rgb,
                "ref_rgb": ref_rgb,
                "cand_mask": cm,
                "ret_rgb_small": cv2.resize(ret_rgb, (112, 112), interpolation=cv2.INTER_AREA) if save_rgb else None,
                "ref_rgb_small": cv2.resize(ref_rgb, (112, 112), interpolation=cv2.INTER_AREA) if save_rgb else None,
            })

    n_total = len(items)
    print(f"[STEP 3] Extracting DINOv2 16x16x384 features for {n_total} pairs ({n_total*2} crops) in batches ...", flush=True)

    f_ref_list, f_ret_list, cm_list, y_list, meta_list = [], [], [], [], []
    test_ret_rgbs, test_ref_rgbs, test_indices = [], [], []

    bs = 16  # 16 pairs = 32 images per batch
    t_ex = time.perf_counter()
    with torch.no_grad():
        for start in range(0, n_total, bs):
            chunk = items[start:start + bs]
            tensors = []
            for it in chunk:
                tensors.append(tf(it["ref_rgb"]))
                tensors.append(tf(it["ret_rgb"]))
            batch = torch.stack(tensors, dim=0)
            feats = backbone.get_intermediate_layers(batch, n=1)[0]  # (2*B, 256, 384)
            feats = feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            feats = feats.view(len(chunk), 2, 16, 16, 384).half()  # fp16 saves 50% RAM/disk!

            for j, it in enumerate(chunk):
                idx_global = start + j
                f_ref_list.append(feats[j, 0])
                f_ret_list.append(feats[j, 1])
                cm_list.append(torch.from_numpy(it["cand_mask"]))
                y_list.append(it["meta"]["y"])
                meta_list.append(it["meta"])
                if it["ret_rgb_small"] is not None:
                    test_indices.append(idx_global)
                    test_ret_rgbs.append(it["ret_rgb_small"])
                    test_ref_rgbs.append(it["ref_rgb_small"])

            done = min(n_total, start + bs)
            if done % 256 == 0 or done == n_total:
                elapsed = time.perf_counter() - t_ex
                rate = done / max(elapsed, 1e-3)
                eta = (n_total - done) / max(rate, 1e-3)
                print(f"  [{done:4d}/{n_total}] {elapsed:.1f}s elapsed | {rate:.1f} pairs/s | ETA {eta:.0f}s", flush=True)

    payload = {
        "f_ref": torch.stack(f_ref_list, dim=0),      # (N, 16, 16, 384) float16
        "f_ret": torch.stack(f_ret_list, dim=0),      # (N, 16, 16, 384) float16
        "cand_mask": torch.stack(cm_list, dim=0),     # (N, 1, 16, 16) float32
        "y": torch.tensor(y_list, dtype=torch.long),  # (N,)
        "meta": meta_list,
        "test_indices": test_indices,
        "test_ret_rgbs": np.stack(test_ret_rgbs, axis=0) if test_ret_rgbs else None,
        "test_ref_rgbs": np.stack(test_ref_rgbs, axis=0) if test_ref_rgbs else None,
    }
    out_pt = os.path.join(CACHE_DIR, "mvtec_pairwise_16x16_cache.pt")
    torch.save(payload, out_pt)
    sz_mb = os.path.getsize(out_pt) / (1024 * 1024)
    print(f"\n[DONE] Saved {out_pt} ({sz_mb:.1f} MB) in {time.perf_counter()-t0:.1f}s.", flush=True)
    print("Final counts by (split, category, y):", dict(Counter((m["split"], m["category"], m["y"]) for m in meta_list)))


if __name__ == "__main__":
    build_cache()
