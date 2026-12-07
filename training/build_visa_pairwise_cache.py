"""
training/build_visa_pairwise_cache.py
=====================================
Builds a leak-free, aligned pairwise DINOv2 16x16x384 cache for VisA (ECCV 2022)
on E:\\Public_Defect_Datasets\\cache\\visa_pairwise_16x16_cache.pt.

Categories (identical-layout / single-object aligned subsets):
  - `chewinggum` [100% UNSEEN HELD-OUT VisA category — white glossy single object]
  - `pcb1`, `pcb2`, `candle` [60% train / 40% held-out test by sorted image filename]
"""

import glob
import os
import random
import sys
import time
from collections import Counter
from typing import Any, Dict, List, Tuple

os.environ["TORCH_HOME"] = r"E:\Ceramic_Defect_Benchmark\cache\torch"
os.environ["HF_HOME"] = r"E:\Ceramic_Defect_Benchmark\cache\huggingface"

import cv2
import numpy as np
import torch
from torchvision import transforms

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

VISA_ROOT = r"E:\Public_Defect_Datasets\visa"
CACHE_DIR = r"E:\Public_Defect_Datasets\cache"
os.makedirs(CACHE_DIR, exist_ok=True)

SEED = 1042
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

UNSEEN_VISA_CATS = {"chewinggum"}
TRAIN_VISA_CATS = ["pcb1", "pcb2", "candle"]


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


def fast_align_ref_to_ret(ref_bgr: np.ndarray, ret_bgr: np.ndarray) -> np.ndarray:
    """Fast SIFT+RANSAC affine alignment computed at 512px scale and applied at full res."""
    h, w = ret_bgr.shape[:2]
    if ref_bgr.shape[:2] != (h, w):
        ref_bgr = cv2.resize(ref_bgr, (w, h), interpolation=cv2.INTER_AREA)
    sc = 512.0 / max(h, w)
    sw, sh = max(64, int(round(w * sc))), max(64, int(round(h * sc)))
    g1 = cv2.cvtColor(cv2.resize(ref_bgr, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(cv2.resize(ret_bgr, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)

    sift = cv2.SIFT_create(nfeatures=500)
    kp1, des1 = sift.detectAndCompute(g1, None)
    kp2, des2 = sift.detectAndCompute(g2, None)
    if des1 is None or des2 is None or len(kp1) < 12 or len(kp2) < 12:
        return ref_bgr
    bf = cv2.BFMatcher(cv2.NORM_L2)
    matches = bf.knnMatch(des1, des2, k=2)
    good = [m for m, n in matches if m.distance < 0.72 * n.distance]
    if len(good) < 10:
        return ref_bgr

    pts1 = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2) / sc
    pts2 = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2) / sc
    M, inliers = cv2.estimateAffinePartial2D(pts1, pts2, method=cv2.RANSAC, ransacReprojThreshold=5.0)
    if M is None or inliers is None or int(inliers.sum()) < 10:
        return ref_bgr
    scale = float(np.hypot(M[0, 0], M[0, 1]))
    angle_deg = abs(float(np.degrees(np.arctan2(M[1, 0], M[0, 0]))))
    if not (0.88 <= scale <= 1.12) or angle_deg > 18.0:
        return ref_bgr
    return cv2.warpAffine(ref_bgr, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def apply_phone_augment(img_bgr: np.ndarray, rng: random.Random) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), rng.uniform(-4.0, 4.0), rng.uniform(0.97, 1.03))
    M[0, 2] += rng.uniform(-5.0, 5.0)
    M[1, 2] += rng.uniform(-5.0, 5.0)
    out = cv2.warpAffine(img_bgr, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    gamma = rng.uniform(0.84, 1.20)
    lut = np.array([((i / 255.0) ** gamma) * 255.0 for i in range(256)], dtype=np.uint8)
    out = cv2.LUT(out, lut)
    if rng.random() < 0.35:
        ok, enc = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), rng.randint(70, 88)])
        if ok:
            out = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return out


def extract_crop_and_mask(ret_bgr: np.ndarray, ref_bgr: np.ndarray, bbox: Tuple[int, int, int, int], g_sz: int = 16):
    h_img, w_img = ret_bgr.shape[:2]
    x, y, w, h = bbox
    cx, cy = x + w / 2.0, y + h / 2.0
    side = int(np.clip(round(max(w, h) * 2.5), 96, 384))
    side = min(side, min(h_img, w_img))
    half = side // 2
    x1 = max(0, min(w_img - side, int(round(cx)) - half))
    y1 = max(0, min(h_img - side, int(round(cy)) - half))
    x2, y2 = min(w_img, x1 + side), min(h_img, y1 + side)
    cw, ch = max(1, x2 - x1), max(1, y2 - y1)

    crop_px = g_sz * 14
    ret_rgb = cv2.cvtColor(cv2.resize(ret_bgr[y1:y2, x1:x2], (crop_px, crop_px), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    ref_rgb = cv2.cvtColor(cv2.resize(ref_bgr[y1:y2, x1:x2], (crop_px, crop_px), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)

    tx1 = max(0, min(g_sz - 1, int((x - x1) * float(g_sz) / float(cw))))
    tx2 = max(tx1, min(g_sz - 1, int((x + w - x1) * float(g_sz) / float(cw))))
    ty1 = max(0, min(g_sz - 1, int((y - y1) * float(g_sz) / float(ch))))
    ty2 = max(ty1, min(g_sz - 1, int((y + h - y1) * float(g_sz) / float(ch))))

    cm = np.zeros((1, g_sz, g_sz), dtype=np.float32)
    cm[0, ty1:ty2 + 1, tx1:tx2 + 1] = 1.0
    return ret_rgb, ref_rgb, cm


def get_visa_mask_bbox(mask_path: str, img_shape: Tuple[int, int]):
    h_img, w_img = img_shape
    m = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if m is None:
        return None
    if m.shape[:2] != (h_img, w_img):
        m = cv2.resize(m, (w_img, h_img), interpolation=cv2.INTER_NEAREST)
    # VisA masks use pixel values > 0 (e.g., 1, 2, or 255) for anomaly regions!
    mb = (m > 0).astype(np.uint8) * 255
    num, _, stats, _ = cv2.connectedComponentsWithStats(mb, connectivity=8)
    best = None
    best_area = 0
    for k in range(1, num):
        area = int(stats[k, cv2.CC_STAT_AREA])
        if area > best_area and area >= 8:
            best_area = area
            best = (
                int(stats[k, cv2.CC_STAT_LEFT]),
                int(stats[k, cv2.CC_STAT_TOP]),
                int(stats[k, cv2.CC_STAT_WIDTH]),
                int(stats[k, cv2.CC_STAT_HEIGHT]),
            )
    return best


def build_visa_cache():
    t0 = time.perf_counter()
    rng = random.Random(SEED)
    all_cats = sorted(list(UNSEEN_VISA_CATS) + TRAIN_VISA_CATS)
    raw_recs = []

    for cat in all_cats:
        cdir = os.path.join(VISA_ROOT, cat, "Data")
        norms = sorted(glob.glob(os.path.join(cdir, "Images", "Normal", "*.JPG")) + glob.glob(os.path.join(cdir, "Images", "Normal", "*.png")))
        anoms = sorted(glob.glob(os.path.join(cdir, "Images", "Anomaly", "*.JPG")) + glob.glob(os.path.join(cdir, "Images", "Anomaly", "*.png")))
        if len(norms) < 30 or len(anoms) < 10:
            continue

        ref_pool = norms[:15]
        is_unseen = cat in UNSEEN_VISA_CATS

        # Split normals strictly: test normals from norms[15:115], train normals from norms[115:265]
        test_norms = norms[15:115] if is_unseen else norms[15:75]
        train_norms = norms[115:235]

        # Anomalies
        for idx, apath in enumerate(anoms):
            stem = os.path.splitext(os.path.basename(apath))[0]
            mpath = os.path.join(cdir, "Masks", "Anomaly", f"{stem}.png")
            if not os.path.exists(mpath):
                continue
            split = "test_unseen" if is_unseen else ("train" if (idx % 5) in (0, 1, 2) else "test_indomain")
            ref_p = ref_pool[idx % len(ref_pool)]
            raw_recs.append({"category": cat, "split": split, "y": 1, "ret_path": apath, "ref_path": ref_p, "mask_path": mpath, "augment": False})
            if split == "train":
                raw_recs.append({"category": cat, "split": split, "y": 1, "ret_path": apath, "ref_path": ref_pool[(idx + 5) % len(ref_pool)], "mask_path": mpath, "augment": True})

        # Held-out normal test pairs
        for idx, gpath in enumerate(test_norms):
            split = "test_unseen" if is_unseen else "test_indomain"
            raw_recs.append({"category": cat, "split": split, "y": 0, "ret_path": gpath, "ref_path": ref_pool[idx % len(ref_pool)], "mask_path": None, "augment": False})

        # Normal train pairs (strictly disjoint images)
        if not is_unseen:
            for idx, gpath in enumerate(train_norms):
                raw_recs.append({"category": cat, "split": "train", "y": 0, "ret_path": gpath, "ref_path": ref_pool[idx % len(ref_pool)], "mask_path": None, "augment": False})
                if idx < 60:
                    raw_recs.append({"category": cat, "split": "train", "y": 0, "ret_path": gpath, "ref_path": ref_pool[(idx + 7) % len(ref_pool)], "mask_path": None, "augment": True})

    print("[VisA] Raw record counts:", dict(Counter((r["split"], r["y"]) for r in raw_recs)), flush=True)

    # First prepare crops (fast!)
    items = []
    img_cache: Dict[str, np.ndarray] = {}

    def read_bgr(p: str):
        if p not in img_cache:
            if len(img_cache) > 250:
                img_cache.clear()
            img_cache[p] = cv2.imread(p)
        return img_cache[p]

    t_prep = time.perf_counter()
    for i, r in enumerate(raw_recs):
        ret_im = read_bgr(r["ret_path"])
        ref_im = read_bgr(r["ref_path"])
        if ret_im is None or ref_im is None:
            continue
        h, w = ret_im.shape[:2]
        if r["y"] == 1:
            bb = get_visa_mask_bbox(r["mask_path"], (h, w))
            if bb is None:
                continue
        else:
            bw = rng.randint(max(24, w // 18), max(48, w // 6))
            bh = rng.randint(max(24, h // 18), max(48, h // 6))
            x1 = rng.randint(int(w * 0.22), max(int(w * 0.22), int(w * 0.78) - bw))
            y1 = rng.randint(int(h * 0.22), max(int(h * 0.22), int(h * 0.78) - bh))
            bb = (x1, y1, bw, bh)

        ret_work = apply_phone_augment(ret_im, rng) if r["augment"] else ret_im
        ref_al = fast_align_ref_to_ret(ref_im, ret_work)
        ret_rgb, ref_rgb, cm = extract_crop_and_mask(ret_work, ref_al, bb, g_sz=16)
        save_rgb = (r["split"] != "train")
        items.append({
            "meta": {
                "dataset": "visa",
                "category": r["category"],
                "split": r["split"],
                "defect_type": "anomaly" if r["y"] == 1 else "good",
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
        if (i + 1) % 300 == 0:
            print(f"  [VisA prep] {i+1}/{len(raw_recs)} ({time.perf_counter()-t_prep:.1f}s)", flush=True)

    print(f"[VisA] Prepared {len(items)} crops in {time.perf_counter()-t_prep:.1f}s. Running DINOv2...", flush=True)
    backbone = load_dinov2()
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    f_ref_list, f_ret_list, cm_list, y_list, meta_list = [], [], [], [], []
    test_ret_rgbs, test_ref_rgbs, test_indices = [], [], []
    bs = 16
    t_ex = time.perf_counter()
    with torch.no_grad():
        for start in range(0, len(items), bs):
            chunk = items[start:start + bs]
            tensors = []
            for it in chunk:
                tensors.append(tf(it["ref_rgb"]))
                tensors.append(tf(it["ret_rgb"]))
            feats = backbone.get_intermediate_layers(torch.stack(tensors, dim=0), n=1)[0]
            feats = feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            feats = feats.view(len(chunk), 2, 16, 16, 384).half()
            for j, it in enumerate(chunk):
                f_ref_list.append(feats[j, 0])
                f_ret_list.append(feats[j, 1])
                cm_list.append(torch.from_numpy(it["cand_mask"]))
                y_list.append(it["meta"]["y"])
                meta_list.append(it["meta"])
                if it["ret_rgb_small"] is not None:
                    test_indices.append(start + j)
                    test_ret_rgbs.append(it["ret_rgb_small"])
                    test_ref_rgbs.append(it["ref_rgb_small"])
            done = min(len(items), start + bs)
            if done % 256 == 0 or done == len(items):
                print(f"  [VisA DINOv2] {done}/{len(items)} ({time.perf_counter()-t_ex:.1f}s)", flush=True)

    out_pt = os.path.join(CACHE_DIR, "visa_pairwise_16x16_cache.pt")
    torch.save({
        "f_ref": torch.stack(f_ref_list, dim=0),
        "f_ret": torch.stack(f_ret_list, dim=0),
        "cand_mask": torch.stack(cm_list, dim=0),
        "y": torch.tensor(y_list, dtype=torch.long),
        "meta": meta_list,
        "test_indices": test_indices,
        "test_ret_rgbs": np.stack(test_ret_rgbs, axis=0) if test_ret_rgbs else None,
        "test_ref_rgbs": np.stack(test_ref_rgbs, axis=0) if test_ref_rgbs else None,
    }, out_pt)
    print(f"[VisA DONE] Saved {out_pt} ({os.path.getsize(out_pt)/1e6:.1f} MB) in {time.perf_counter()-t0:.1f}s.", flush=True)
    print("Final VisA counts:", dict(Counter((m["split"], m["category"], m["y"]) for m in meta_list)))


if __name__ == "__main__":
    build_visa_cache()
