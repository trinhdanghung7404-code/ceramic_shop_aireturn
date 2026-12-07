"""
Download and extract identical-instance Public Defect Datasets to E:\\Public_Defect_Datasets\\
(NEVER writes to C: drive, which only has ~2.1 GB free).

Datasets:
  1. MVTec AD (CVPR 2019): bottle, capsule, pill, metal_nut (via XavierZXY/MvT-tar on Hugging Face)
  2. Real-IAD (CVPR 2024): realiad_1024/porcelain_doll.zip + realiad_jsons.zip (if publicly accessible)
"""

import os
import tarfile
import zipfile
import time

OUT_ROOT = r"E:\Public_Defect_Datasets"
HF_CACHE = r"E:\Ceramic_Defect_Benchmark\cache\huggingface"
os.environ["HF_HOME"] = HF_CACHE
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.makedirs(OUT_ROOT, exist_ok=True)

from huggingface_hub import hf_hub_download


def download_mvtec():
    mvtec_dir = os.path.join(OUT_ROOT, "mvtec_ad")
    os.makedirs(mvtec_dir, exist_ok=True)
    cats = ["bottle", "capsule", "pill", "metal_nut"]
    for cat in cats:
        cat_dir = os.path.join(mvtec_dir, cat)
        if os.path.isdir(os.path.join(cat_dir, "test")):
            print(f"[MVTec AD] Already extracted: {cat}", flush=True)
            continue
        t0 = time.perf_counter()
        print(f"[MVTec AD] Downloading {cat}.tar.xz ...", flush=True)
        local_tar = hf_hub_download(
            repo_id="XavierZXY/MvT-tar",
            filename=f"{cat}.tar.xz",
            repo_type="dataset",
            local_dir=os.path.join(OUT_ROOT, "_archives", "mvtec_ad"),
        )
        print(f"[MVTec AD] Extracting {cat}.tar.xz ({time.perf_counter()-t0:.1f}s) ...", flush=True)
        with tarfile.open(local_tar, "r:xz") as tf:
            tf.extractall(mvtec_dir)
        print(f"[MVTec AD] Done: {cat}", flush=True)


def try_download_realiad():
    realiad_dir = os.path.join(OUT_ROOT, "real_iad")
    os.makedirs(realiad_dir, exist_ok=True)
    targets = ["realiad_1024/porcelain_doll.zip", "realiad_jsons.zip"]
    for fn in targets:
        try:
            print(f"[Real-IAD] Attempting download {fn} ...", flush=True)
            local_zip = hf_hub_download(
                repo_id="Real-IAD/Real-IAD",
                filename=fn,
                repo_type="dataset",
                local_dir=os.path.join(OUT_ROOT, "_archives", "real_iad"),
            )
            print(f"[Real-IAD] Extracting {fn} ...", flush=True)
            with zipfile.ZipFile(local_zip, "r") as zf:
                zf.extractall(realiad_dir)
            print(f"[Real-IAD] Done: {fn}", flush=True)
        except Exception as e:
            print(f"[Real-IAD] Skipped {fn} ({type(e).__name__}: {str(e)[:200]})", flush=True)
            return False
    return True


if __name__ == "__main__":
    download_mvtec()
    ok_ri = try_download_realiad()
    print(f"\n[SUMMARY] MVTec AD ready under {os.path.join(OUT_ROOT, 'mvtec_ad')} | Real-IAD porcelain_doll ok={ok_ri}")
