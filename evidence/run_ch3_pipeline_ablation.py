import os, sys, json, time, math, tempfile
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

ROOT = Path(r"C:\Users\Admin\Documents\Module4_AIReturn")
BENCH_ROOT = Path(r"E:\Ceramic_Defect_Benchmark")
OUT_JSON = Path(r"C:\Users\Admin\.gemini\antigravity\brain\77839c23-2594-44f3-8c08-7e3719ca786c\scratch\ch3_ablation_results.json")

SC_DIR = {
    "D1": "D1_Standard",
    "D2": "D2_Specular_Glare",
    "D3": "D3_Illumination",
    "D4": "D4_Perspective_Tilt",
}

os.environ.setdefault("TORCH_HOME", str(BENCH_ROOT / "cache" / "torch"))
os.environ.setdefault("HF_HOME", str(BENCH_ROOT / "cache" / "huggingface"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

_PIPE = None
_TMP_OUT = None

def _init_worker(ablation_mode: str):
    global _PIPE, _TMP_OUT
    sys.path.insert(0, str(ROOT))
    import torch, cv2
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    from core.pipeline import ReferencePipeline
    _PIPE = ReferencePipeline(profiles_dir=str(ROOT / "data" / "profiles"))
    _TMP_OUT = tempfile.mkdtemp(prefix=f"abl_{ablation_mode}_")

    if ablation_mode == "no_pillar2b":
        def _noop_p2b(defect_items, *args, **kwargs):
            se2_maps = kwargs.get("se2_maps", None)
            return defect_items, se2_maps
        _PIPE._seed_global_se2_elastica = _noop_p2b

    elif ablation_mode == "no_farneback":
        def _noop_flow(ret_bgr_phot, ref_warped, ref_edge_tol_warped, valid_inspect_mask, *args, **kwargs):
            return ref_warped, ref_edge_tol_warped, False, 0.0, 99.0
        _PIPE._align_diffeomorphic_flow = _noop_flow

    elif ablation_mode == "no_pairwise_verifier":
        _PIPE.pairwise_verifier = None

def _run_one(task):
    sc, item_id, gt_type, gt_b, img_path, prof_id = task
    t0 = time.perf_counter()
    try:
        rep = _PIPE.inspect_return(
            return_img_path=img_path,
            product_id=prof_id,
            output_dir=_TMP_OUT,
        )
        elapsed = time.perf_counter() - t0
        defects = [
            {
                "category": d.get("category", ""),
                "bbox": d.get("bbox", [0, 0, 0, 0]),
                "source": d.get("source", ""),
            }
            for d in rep.get("defects", [])
        ]
        return {
            "sc": sc,
            "id": item_id,
            "gt_type": gt_type,
            "gt_b": gt_b,
            "elapsed_s": round(elapsed, 4),
            "defects": defects,
            "error": None,
        }
    except Exception as e:
        return {
            "sc": sc,
            "id": item_id,
            "gt_type": gt_type,
            "gt_b": gt_b,
            "elapsed_s": round(time.perf_counter() - t0, 4),
            "defects": [],
            "error": str(e),
        }

def bbox_iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1 = max(ax, bx)
    y1 = max(ay, by)
    x2 = min(ax + aw, bx + bw)
    y2 = min(ay + ah, by + bh)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter <= 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / max(1e-6, union)

def center_dist(a, b):
    acx, acy = a[0] + a[2] / 2.0, a[1] + a[3] / 2.0
    bcx, bcy = b[0] + b[2] / 2.0, b[1] + b[3] / 2.0
    return math.hypot(acx - bcx, acy - bcy)

def score_items(items):
    res = {}
    for sc in ["D1", "D2", "D3", "D4"]:
        sub = [it for it in items if it["sc"] == sc]
        cls_stats = {c: {"tp": 0, "fp": 0, "fn": 0, "ious": []} for c in ["crack", "chip", "stain"]}
        for it in sub:
            gt_c = it["gt_type"]
            gt_b = it["gt_b"]
            preds = it["defects"]
            best_idx = -1
            best_score = -1.0
            best_iou = 0.0
            for idx, p in enumerate(preds):
                if p["category"] == gt_c:
                    iou = bbox_iou(gt_b, p["bbox"])
                    cd = center_dist(gt_b, p["bbox"])
                    if iou > 0.0 or cd <= 55.0:
                        sc_val = iou + (0.001 if cd <= 55.0 else 0.0)
                        if sc_val > best_score:
                            best_score = sc_val
                            best_idx = idx
                            best_iou = iou
            if best_idx >= 0:
                cls_stats[gt_c]["tp"] += 1
                cls_stats[gt_c]["ious"].append(best_iou)
            else:
                cls_stats[gt_c]["fn"] += 1
                cls_stats[gt_c]["ious"].append(0.0)
            for idx, p in enumerate(preds):
                if idx == best_idx:
                    continue
                c = p["category"]
                if c in cls_stats:
                    cls_stats[c]["fp"] += 1
        f1s = []
        per_class = {}
        for c in ["crack", "chip", "stain"]:
            tp, fp, fn = cls_stats[c]["tp"], cls_stats[c]["fp"], cls_stats[c]["fn"]
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
            f1s.append(f1)
            per_class[c] = {"tp": tp, "fp": fp, "fn": fn, "prec": round(prec * 100, 2), "rec": round(rec * 100, 2), "f1": round(f1, 4)}
        mean_iou = sum(sum(cls_stats[c]["ious"]) / max(1, len(cls_stats[c]["ious"])) for c in ["crack", "chip", "stain"]) / 3.0
        res[sc] = {
            "n": len(sub),
            "macro_f1": round(sum(f1s) / 3.0, 4),
            "mean_iou_all": round(mean_iou, 4),
            "total_fp": sum(cls_stats[c]["fp"] for c in ["crack", "chip", "stain"]),
            "total_fn": sum(cls_stats[c]["fn"] for c in ["crack", "chip", "stain"]),
            "per_class": per_class,
        }
    mean_mf1 = round(sum(res[sc]["macro_f1"] for sc in ["D1", "D2", "D3", "D4"]) / 4.0, 4)
    return res, mean_mf1

def build_tasks():
    base = json.loads((ROOT / "evidence/v12_post_pillar2b_d1_d4_report.json").read_text(encoding="utf-8"))
    tasks = []
    missing = 0
    for it in base["items"]:
        sc = it["sc"]
        item_id = it["id"]
        parts = item_id.split("_")
        prof_id = "_".join(parts[:3])  # e.g. B1_01_front
        img_path = BENCH_ROOT / SC_DIR[sc] / f"{item_id}.png"
        if not img_path.exists():
            missing += 1
            continue
        tasks.append((sc, item_id, it["gt_type"], it["gt_b"], str(img_path), prof_id))
    return tasks, missing

def main():
    tasks, missing = build_tasks()
    print(f"Prepared {len(tasks)} tasks (missing={missing})", flush=True)
    if missing > 0:
        raise RuntimeError(f"Missing {missing} benchmark images!")

    results = {}
    if OUT_JSON.exists():
        results = json.loads(OUT_JSON.read_text(encoding="utf-8"))

    modes = ["no_pillar2b", "no_farneback", "no_pairwise_verifier"]
    for mode in modes:
        if mode in results and results[mode].get("completed"):
            print(f"[SKIP] {mode} already completed: MeanMF1={results[mode]['mean_mf1']}", flush=True)
            continue
        print(f"\n=== RUNNING ABLATION: {mode} (306 images, 4 workers) ===", flush=True)
        t0 = time.perf_counter()
        out_items = []
        errors = 0
        with ProcessPoolExecutor(max_workers=4, initializer=_init_worker, initargs=(mode,)) as ex:
            futs = [ex.submit(_run_one, t) for t in tasks]
            for i, fut in enumerate(as_completed(futs), 1):
                r = fut.result()
                if r["error"]:
                    errors += 1
                out_items.append(r)
                if i % 60 == 0 or i == len(tasks):
                    print(f"  [{mode}] {i}/{len(tasks)} done ({time.perf_counter()-t0:.1f}s, errs={errors})", flush=True)
        wall_s = round(time.perf_counter() - t0, 2)
        latencies = sorted(it["elapsed_s"] for it in out_items)
        mean_lat = round(sum(latencies) / len(latencies), 4)
        p95_lat = round(latencies[int(0.95 * len(latencies))], 4)
        sc_res, mean_mf1 = score_items(out_items)
        results[mode] = {
            "completed": True,
            "wall_s": wall_s,
            "errors": errors,
            "latency_s": {"mean": mean_lat, "p95": p95_lat},
            "mean_mf1": mean_mf1,
            "scenarios": sc_res,
        }
        OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"=== DONE {mode}: MeanMF1={mean_mf1} | wall={wall_s}s | mean_lat={mean_lat}s | D1={sc_res['D1']['macro_f1']} D2={sc_res['D2']['macro_f1']} D3={sc_res['D3']['macro_f1']} D4={sc_res['D4']['macro_f1']} ===", flush=True)

if __name__ == "__main__":
    main()
