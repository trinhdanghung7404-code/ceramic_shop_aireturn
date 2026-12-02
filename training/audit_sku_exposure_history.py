import os, glob, re, json
from collections import defaultdict

skus = [f"B{i}" for i in range(1, 23) if i not in [16, 18]]
print(f"Auditing all {len(skus)} SKUs: {skus}")

search_roots = [
    r"C:\Users\Admin\Documents\Module4_AIReturn\training",
    r"C:\Users\Admin\Documents\Module4_AIReturn\eval_results",
    r"C:\Users\Admin\Documents\Module4_AIReturn\data",
    r"C:\Users\Admin\Documents\Module4_AIReturn\v3",
    r"C:\Users\Admin\Documents\Module4_AIReturn\core",
    r"C:\Users\Admin\Documents\Module4-main\Module4-main\preprocessing\capture_server"
]

sku_hits = {sku: defaultdict(list) for sku in skus}

for root in search_roots:
    if not os.path.exists(root):
        continue
    for dirpath, dirnames, filenames in os.walk(root):
        # Skip pycache and hidden dirs
        if "__pycache__" in dirpath or ".git" in dirpath:
            continue
        for fn in filenames:
            ext = os.path.splitext(fn)[1].lower()
            if ext not in [".py", ".json", ".md", ".txt", ".sh", ".pt"]:
                continue
            fpath = os.path.join(dirpath, fn)
            rel_path = os.path.relpath(fpath, r"C:\Users\Admin\Documents")
            
            try:
                # If pt or binary, just check filename
                if ext == ".pt":
                    content = fn
                else:
                    with open(fpath, encoding="utf-8", errors="ignore") as f:
                        content = f.read()
            except Exception:
                content = fn

            for sku in skus:
                # Look for SKU with word boundaries or pattern like B1_, B1/, "B1"
                pattern = rf"(?:\b|_){sku}(?:_|\b|/|\\|\"|\')"
                matches = re.findall(pattern, content)
                if matches or (rf"_{sku}_" in fn) or (rf"{sku}_" in fn):
                    category = "training_script" if "training" in dirpath else \
                               "eval_results" if "eval_results" in dirpath else \
                               "pipeline_code" if "v3" in dirpath or "core" in dirpath else \
                               "data_profile" if "data" in dirpath else "other"
                    sku_hits[sku][category].append(rel_path)

print("\n--- SKU EXPOSURE SUMMARY ---")
for sku in skus:
    cats = sku_hits[sku]
    total_files = sum(len(v) for v in cats.values())
    print(f"\n==================== SKU: {sku} (Hits in {total_files} files) ====================")
    for cat, files in cats.items():
        print(f"  [{cat}] ({len(files)} files):")
        # Print first 5 files
        for f in files[:5]:
            print(f"     - {f}")
        if len(files) > 5:
            print(f"     ... and {len(files) - 5} more files")

with open(r"C:\Users\Admin\Documents\Module4_AIReturn\eval_results\sku_exposure_audit.json", "w") as f:
    json.dump({sku: {cat: list(set(files)) for cat, files in cats.items()} for sku, cats in sku_hits.items()}, f, indent=2)

print("\nSaved sku_exposure_audit.json successfully!")
