"""
Download additional MVTec AD identical-instance objects (transistor, toothbrush)
and VisA (ECCV 2022, 1.93 GB open AWS S3) to E:\\Public_Defect_Datasets\\.
"""

import os
import tarfile
import time
import requests

OUT_ROOT = r"E:\Public_Defect_Datasets"
os.environ["HF_HOME"] = r"E:\Ceramic_Defect_Benchmark\cache\huggingface"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

from huggingface_hub import hf_hub_download


def download_more_mvtec():
    mvtec_dir = os.path.join(OUT_ROOT, "mvtec_ad")
    for cat in ["transistor", "toothbrush"]:
        if os.path.isdir(os.path.join(mvtec_dir, cat, "test")):
            print(f"[MVTec AD] Already ready: {cat}", flush=True)
            continue
        t0 = time.perf_counter()
        print(f"[MVTec AD] Downloading {cat}.tar.xz ...", flush=True)
        local_tar = hf_hub_download(
            repo_id="XavierZXY/MvT-tar",
            filename=f"{cat}.tar.xz",
            repo_type="dataset",
            local_dir=os.path.join(OUT_ROOT, "_archives", "mvtec_ad"),
        )
        print(f"[MVTec AD] Extracting {cat} ({time.perf_counter()-t0:.1f}s) ...", flush=True)
        with tarfile.open(local_tar, "r:xz") as tf:
            tf.extractall(mvtec_dir)
        print(f"[MVTec AD] Done: {cat}", flush=True)


def download_visa():
    visa_dir = os.path.join(OUT_ROOT, "visa")
    if os.path.isdir(os.path.join(visa_dir, "capsules")) and os.path.isdir(os.path.join(visa_dir, "candle")):
        print("[VisA] Already extracted.", flush=True)
        return
    os.makedirs(visa_dir, exist_ok=True)
    arch_dir = os.path.join(OUT_ROOT, "_archives", "visa")
    os.makedirs(arch_dir, exist_ok=True)
    tar_path = os.path.join(arch_dir, "VisA_20220922.tar")
    url = "https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar"

    existing = os.path.getsize(tar_path) if os.path.exists(tar_path) else 0
    if existing < 1_900_000_000:
        t0 = time.perf_counter()
        headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}
        print(f"[VisA] Resuming/streaming download from byte {existing:,} -> {tar_path} ...", flush=True)
        with requests.get(url, stream=True, headers=headers, timeout=60) as r:
            r.raise_for_status()
            mode = "ab" if (existing > 0 and r.status_code == 206) else "wb"
            got = existing if mode == "ab" else 0
            total = got + int(r.headers.get("Content-Length", 0))
            last_p = int(got * 100 / max(total, 1))
            with open(tar_path, mode) as f:
                for chunk in r.iter_content(chunk_size=4 * 1024 * 1024):
                    if chunk:
                        f.write(chunk)
                        got += len(chunk)
                        pct = int(got * 100 / max(total, 1))
                        if pct >= last_p + 10:
                            print(f"  [VisA] {pct}% ({got/1e6:.0f}/{total/1e6:.0f} MB, {time.perf_counter()-t0:.1f}s)", flush=True)
                            last_p = pct
        print(f"[VisA] Download complete ({time.perf_counter()-t0:.1f}s).", flush=True)

    # Extract only the clean aligned single/consistent subsets we need (plus split_csv) to save disk & time
    keep_prefixes = ("candle/", "capsules/", "chewinggum/", "pcb1/", "pcb2/", "split_csv/")
    print("[VisA] Extracting selected subsets ...", flush=True)
    t1 = time.perf_counter()
    extracted = 0
    with tarfile.open(tar_path, "r:") as tf:
        for m in tf.getmembers():
            norm = m.name.lstrip("./")
            if norm.startswith(keep_prefixes):
                tf.extract(m, visa_dir)
                extracted += 1
    print(f"[VisA] Extracted {extracted} entries in {time.perf_counter()-t1:.1f}s.", flush=True)


if __name__ == "__main__":
    download_more_mvtec()
    download_visa()
    print("[ALL DONE] MVTec AD (6 categories) + VisA (5 categories) ready on E:.")
