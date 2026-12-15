"""
training/build_mpdd_pairwise_cache.py
=====================================
Builds a leak-free, aligned pairwise benchmark cache on E:\\Public_Defect_Datasets\\cache\\mpdd_pairwise_16x16_cache.pt
from MPDD (Metal Parts Defect Detection, IEEE 2021):
  - `metal_plate`: 100% UNSEEN HELD-OUT (all 26 good + 71 defect official test images)
  - `bracket_black`, `bracket_brown`, `bracket_white`, `connector`, `tubes`:
      * deterministic 60% train / 40% test_indomain split by sorted filename on defect images
      * normal train strictly from train/good; normal test strictly from test/good
      * reference image `ref` is always a distinct train/good image (cross-instance reference pairing)
"""

import glob
import os
import random
import sys
import time
from collections import Counter
from typing import Any, Dict, List

os.environ["TORCH_HOME"] = r"E:\Ceramic_Defect_Benchmark\cache\torch"
os.environ["HF_HOME"] = r"E:\Ceramic_Defect_Benchmark\cache\huggingface"

import cv2
import numpy as np
import torch
from torchvision import transforms

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from training.build_public_benchmark_cache import (
    CACHE_DIR,
    SEED,
    align_ref_to_ret,
    apply_phone_augment,
    extract_crop_and_mask,
    get_mask_bboxes,
    load_dinov2,
    sample_normal_bbox,
)

MPDD_ROOT = r"E:\Public_Defect_Datasets\mpdd\MPDD"
UNSEEN_MPDD_CATS = {"metal_plate"}
TRAIN_MPDD_CATS = ["bracket_black", "bracket_brown", "bracket_white", "connector", "tubes"]


def find_mask_path(cat_dir: str, defect_type: str, img_path: str) -> str:
    stem = os.path.splitext(os.path.basename(img_path))[0]
    gt_dir = os.path.join(cat_dir, "ground_truth", defect_type)
    for cand in [
        os.path.join(gt_dir, f"{stem}_mask.png"),
        os.path.join(gt_dir, f"{stem}.png"),
    ]:
        if os.path.isfile(cand):
            return cand
    return ""


def collect_mpdd_records() -> List[Dict[str, Any]]:
    rng = random.Random(SEED + 202)
    recs: List[Dict[str, Any]] = []

    all_cats = sorted(UNSEEN_MPDD_CATS) + TRAIN_MPDD_CATS
    for cat in all_cats:
        cat_dir = os.path.join(MPDD_ROOT, cat)
        train_good = sorted(glob.glob(os.path.join(cat_dir, "train", "good", "*.*")))
        test_good = sorted(glob.glob(os.path.join(cat_dir, "test", "good", "*.*")))
        if len(train_good) < 2:
            continue

        def pick_ref(exclude_path: str) -> str:
            for _ in range(10):
                p = rng.choice(train_good)
                if p != exclude_path:
                    return p
            return train_good[0]

        test_dir = os.path.join(cat_dir, "test")
        defect_dirs = sorted(
            d for d in os.listdir(test_dir)
            if os.path.isdir(os.path.join(test_dir, d)) and d != "good"
        )
        allow_rot = cat != "metal_plate"
        is_unseen = cat in UNSEEN_MPDD_CATS

        if is_unseen:
            # 100% unseen held-out test
            for p in test_good:
                recs.append({
                    "dataset": "mpdd", "category": cat, "split": "test_unseen",
                    "defect_type": "good", "y": 0, "ret_path": p,
                    "ref_path": pick_ref(p), "mask_path": "", "augment": False, "allow_rot": allow_rot,
                })
            for dt in defect_dirs:
                for p in sorted(glob.glob(os.path.join(test_dir, dt, "*.*"))):
                    mp = find_mask_path(cat_dir, dt, p)
                    if mp:
                        recs.append({
                            "dataset": "mpdd", "category": cat, "split": "test_unseen",
                            "defect_type": dt, "y": 1, "ret_path": p,
                            "ref_path": pick_ref(p), "mask_path": mp, "augment": False, "allow_rot": allow_rot,
                        })
        else:
            # Train/test split on defect images (60/40 by sorted filename)
            n_train_pos = 0
            for dt in defect_dirs:
                imgs = sorted(glob.glob(os.path.join(test_dir, dt, "*.*")))
                split_idx = max(1, int(round(len(imgs) * 0.60)))
                for idx, p in enumerate(imgs):
                    mp = find_mask_path(cat_dir, dt, p)
                    if not mp:
                        continue
                    if idx < split_idx:
                        # Clean + mild phone-augment copy for train
                        recs.append({
                            "dataset": "mpdd", "category": cat, "split": "train",
                            "defect_type": dt, "y": 1, "ret_path": p,
                            "ref_path": pick_ref(p), "mask_path": mp, "augment": False, "allow_rot": allow_rot,
                        })
                        recs.append({
                            "dataset": "mpdd", "category": cat, "split": "train",
                            "defect_type": dt, "y": 1, "ret_path": p,
                            "ref_path": pick_ref(p), "mask_path": mp, "augment": True, "allow_rot": allow_rot,
                        })
                        n_train_pos += 2
                    else:
                        recs.append({
                            "dataset": "mpdd", "category": cat, "split": "test_indomain",
                            "defect_type": dt, "y": 1, "ret_path": p,
                            "ref_path": pick_ref(p), "mask_path": mp, "augment": False, "allow_rot": allow_rot,
                        })

            # Normal train samples from train/good (balanced ~1.2x train positives)
            n_neg_target = min(len(train_good), max(40, int(n_train_pos * 1.2)))
            chosen_good = rng.sample(train_good, n_neg_target)
            for idx, p in enumerate(chosen_good):
                recs.append({
                    "dataset": "mpdd", "category": cat, "split": "train",
                    "defect_type": "good", "y": 0, "ret_path": p,
                    "ref_path": pick_ref(p), "mask_path": "", "augment": (idx % 2 == 1), "allow_rot": allow_rot,
                })

            # Normal held-out test strictly from test/good
            for p in test_good:
                recs.append({
                    "dataset": "mpdd", "category": cat, "split": "test_indomain",
                    "defect_type": "good", "y": 0, "ret_path": p,
                    "ref_path": pick_ref(p), "mask_path": "", "augment": False, "allow_rot": allow_rot,
                })

    return recs


def build_cache():
    t0 = time.perf_counter()
    raw_recs = collect_mpdd_records()
    print(f"[MPDD] Collected {len(raw_recs)} raw records.")
    print("  Breakdown:", dict(Counter((r["split"], r["category"], r["y"]) for r in raw_recs)), flush=True)

    backbone = load_dinov2()
    tf = transforms.Compose([
        transforms.ToPILImage(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    rng = random.Random(SEED + 303)
    img_cache: Dict[str, np.ndarray] = {}

    def read_bgr(p: str) -> np.ndarray:
        if p not in img_cache:
            im = cv2.imread(p)
            if len(img_cache) > 300:
                img_cache.clear()
            img_cache[p] = im
        return img_cache[p]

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
    print(f"[MPDD] Extracting DINOv2 16x16x384 features for {n_total} pairs ...", flush=True)

    f_ref_list, f_ret_list, cm_list, y_list, meta_list = [], [], [], [], []
    test_ret_rgbs, test_ref_rgbs, test_indices = [], [], []
    bs = 16
    t_ex = time.perf_counter()
    with torch.no_grad():
        for start in range(0, n_total, bs):
            chunk = items[start:start + bs]
            tensors = []
            for it in chunk:
                tensors.append(tf(it["ref_rgb"]))
                tensors.append(tf(it["ret_rgb"]))
            batch = torch.stack(tensors, dim=0)
            feats = backbone.get_intermediate_layers(batch, n=1)[0]
            feats = feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            feats = feats.view(len(chunk), 2, 16, 16, 384).half()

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
            if done % 160 == 0 or done == n_total:
                elapsed = time.perf_counter() - t_ex
                rate = done / max(elapsed, 1e-3)
                print(f"  [{done:4d}/{n_total}] {elapsed:.1f}s elapsed | {rate:.1f} pairs/s", flush=True)

    payload = {
        "f_ref": torch.stack(f_ref_list, dim=0),
        "f_ret": torch.stack(f_ret_list, dim=0),
        "cand_mask": torch.stack(cm_list, dim=0),
        "y": torch.tensor(y_list, dtype=torch.long),
        "meta": meta_list,
        "test_indices": test_indices,
        "test_ret_rgbs": np.stack(test_ret_rgbs, axis=0) if test_ret_rgbs else None,
        "test_ref_rgbs": np.stack(test_ref_rgbs, axis=0) if test_ref_rgbs else None,
    }
    out_pt = os.path.join(CACHE_DIR, "mpdd_pairwise_16x16_cache.pt")
    torch.save(payload, out_pt)
    sz_mb = os.path.getsize(out_pt) / (1024 * 1024)
    print(f"\n[DONE] Saved {out_pt} ({sz_mb:.1f} MB) in {time.perf_counter()-t0:.1f}s.", flush=True)
    print("Final counts:", dict(Counter((m["split"], m["category"], m["y"]) for m in meta_list)))


if __name__ == "__main__":
    build_cache()
