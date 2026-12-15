"""
Download and extract MPDD (Metal Parts Defect Detection) dataset strictly to E:\Public_Defect_Datasets\mpdd.
Never writes large files to C:.
"""
import os
import zipfile
import urllib.request
from pathlib import Path

TARGET_DIR = Path(r"E:\Public_Defect_Datasets\mpdd")
ZIP_PATH = TARGET_DIR / "MPDD.zip"
URL = "https://huggingface.co/datasets/meksamiao/mpdd/resolve/main/MPDD.zip"


def main():
    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    if not ZIP_PATH.exists() or ZIP_PATH.stat().st_size < 1_500_000_000:
        print(f"Downloading {URL} -> {ZIP_PATH} ...")
        req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=120) as resp, open(ZIP_PATH, "wb") as f:
            total = int(resp.headers.get("Content-Length", 0))
            downloaded = 0
            chunk_size = 4 * 1024 * 1024
            last_pct = -1
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                f.write(chunk)
                downloaded += len(chunk)
                if total > 0:
                    pct = int(downloaded * 100 / total)
                    if pct >= last_pct + 10:
                        print(f"  {pct}% ({downloaded/1e6:.1f} / {total/1e6:.1f} MB)", flush=True)
                        last_pct = pct
        print(f"Download complete: {ZIP_PATH.stat().st_size / 1e6:.1f} MB")
    else:
        print(f"ZIP already exists: {ZIP_PATH.stat().st_size / 1e6:.1f} MB")

    print(f"Extracting {ZIP_PATH} -> {TARGET_DIR} ...")
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        zf.extractall(TARGET_DIR)
    print("Extraction complete. Top-level contents:")
    for p in sorted(TARGET_DIR.iterdir()):
        print(" ", p.name)
    # Remove zip to save 1.8 GB on E:
    if ZIP_PATH.exists():
        ZIP_PATH.unlink()
        print("Removed MPDD.zip after successful extraction.")


if __name__ == "__main__":
    main()
