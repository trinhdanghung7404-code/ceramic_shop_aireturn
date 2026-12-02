import sys, os, json
sys.path.insert(0, r"C:\Users\Admin\Documents\Module4_AIReturn")
from v3 import ReferencePipelineV3

# 1. Check v3_c_end_to_end_summary.json
print("=" * 80)
print("1. PROPOSALS IN v3_c_end_to_end_summary.json")
print("=" * 80)
with open(r"C:\Users\Admin\Documents\Module4_AIReturn\eval_results\v3_c_end_to_end_summary.json", "r") as f:
    v3c = json.load(f)

for x in v3c.get('normal_results', []):
    img_id = x['id']
    c_list = x.get('confirmed_details', [])
    r_list = x.get('review_details', [])
    n_list = x.get('normal_details', [])
    c_ids = [p['id'] for p in c_list]
    r_ids = [p['id'] for p in r_list]
    n_ids = [p['id'] for p in n_list]
    all_ids = c_ids + r_ids + n_ids
    print(f"{img_id:25s}: Confirmed={len(c_ids):2d}, Review={len(r_ids):2d}, Normal={len(n_ids):2d} | Total Evaluated={len(all_ids):2d}")
    print(f"  First 3: {all_ids[:3]}")
    print(f"  Last 3:  {all_ids[-3:] if len(all_ids)>=3 else all_ids}")

# 2. Check v3_b_proposal_recall_summary.json
print("\n" + "=" * 80)
print("2. PROPOSALS IN v3_b_proposal_recall_summary.json")
print("=" * 80)
with open(r"C:\Users\Admin\Documents\Module4_AIReturn\eval_results\v3_b_proposal_recall_summary.json", "r") as f:
    v3b = json.load(f)

for x in v3b.get('normal_cases', []):
    print(f"{x['id']:25s}: primary_count={x['primary_count']:2d}, reserve_count={x['reserve_count']:4d}, max_energy={x['max_energy']:.4f}")

# 3. Re-run V3 Pipeline on the 5 normal images directly to extract exact Primary & Reserve
print("\n" + "=" * 80)
print("3. LIVE RE-RUN OF REFERENCE PIPELINE (V3-B/V3-C BASE) ON 5 NORMAL IMAGES")
print("=" * 80)
p = ReferencePipelineV3()
prof_id_map = {
    "intact_01_B1_front": "B1_01_front",
    "intact_02_B1_back": "B1_02_back",
    "intact_05_B5_front": "B5_01_front",
    "intact_09_B14_front": "B14_01_front",
    "intact_17_B22_front": "B22_01_front"
}

live_summary = {}
for img_id, prof_id in prof_id_map.items():
    img_p = f"C:\\Users\\Admin\\Documents\\Module4_AIReturn\\data\\intact_30_benchmark\\{img_id}.png"
    prof_p = f"C:\\Users\\Admin\\Documents\\Module4_AIReturn\\data\\profiles\\{prof_id}_profile.pt"
    
    # Run base pipeline (V3-B)
    b_res = p.base_pipeline.inspect_return(img_p, prof_p)
    primary_props = b_res["proposals"]["primary_proposals"]
    reserve_props = b_res["proposals"]["reserve_pool"]
    raw_props = b_res["proposals"]["total_raw_proposals"]
    
    # Run full V3-C
    rep = p.inspect_return(img_p, prof_p)
    all_cands = rep["confirmed_defects"] + rep["needs_human_review_items"] + rep["normal_candidates"]
    
    primary_ids = [pr.get("candidate_id", pr.get("id")) for pr in primary_props]
    reserve_ids = [pr.get("candidate_id", pr.get("id")) for pr in reserve_props]
    cand_ids = [c["candidate_id"] for c in all_cands]
    
    print(f"{img_id:25s}:")
    print(f"  V3-B Raw Proposals:      {raw_props:4d}")
    print(f"  V3-B Primary Proposals:  {len(primary_props):4d}")
    print(f"  V3-B Reserve Pool:       {len(reserve_props):4d}")
    print(f"  V3-C Evaluated Cands:    {len(all_cands):4d} (Confirmed={len(rep['confirmed_defects'])}, Review={len(rep['needs_human_review_items'])}, Normal={len(rep['normal_candidates'])})")
    print(f"  Primary ID count == V3-C Evaluated: {len(primary_ids) == len(all_cands)}")
    print(f"  Primary IDs matches Evaluated IDs:  {primary_ids == cand_ids}")
    print(f"  First 3 Primary IDs: {primary_ids[:3]}")
    print(f"  Last 3 Primary IDs:  {primary_ids[-3:] if len(primary_ids)>=3 else primary_ids}")
    
    live_summary[img_id] = {
        "raw_count": raw_props,
        "primary_count": len(primary_props),
        "reserve_count": len(reserve_props),
        "primary_ids": primary_ids,
        "reserve_ids_count": len(reserve_ids),
        "first_5_reserve_ids": reserve_ids[:5],
        "v3_c_confirmed": len(rep['confirmed_defects']),
        "v3_c_review": len(rep['needs_human_review_items']),
        "v3_c_normal": len(rep['normal_candidates'])
    }

print("\n" + "=" * 80)
print("TOTAL PRIMARY PROPOSALS SUM ACROSS 5 NORMAL IMAGES:")
tot_pri = sum(v["primary_count"] for v in live_summary.values())
tot_res = sum(v["reserve_count"] for v in live_summary.values())
tot_raw = sum(v["raw_count"] for v in live_summary.values())
print(f"Total Raw Proposals:     {tot_raw}")
print(f"Total Primary Proposals: {tot_pri}")
print(f"Total Reserve Proposals: {tot_res}")

# Check intact_17_B22_front quota breakdown in detail
print("\n" + "=" * 80)
print("DEEP DIVE: WHY intact_17_B22_front HAS 28 PRIMARY PROPOSALS (NOT 60)")
print("=" * 80)
img_p = r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_17_B22_front.png"
prof_p = r"C:\Users\Admin\Documents\Module4_AIReturn\data\profiles\B22_01_front_profile.pt"
b_res = p.base_pipeline.inspect_return(img_p, prof_p)
pri = b_res["proposals"]["primary_proposals"]
res = b_res["proposals"]["reserve_pool"]

# Check zone breakdown of primary in B22
zones = {}
for pr in pri:
    z = pr.get("zone", "UNKNOWN")
    tier = pr.get("tier", "UNKNOWN")
    key = f"{z}_{tier}"
    zones[key] = zones.get(key, 0) + 1
print(f"B22 Primary proposals by zone/tier: {zones}")
print(f"B22 Total Primary = {len(pri)}")

with open(r"C:\Users\Admin\Documents\Module4_AIReturn\eval_results\normal_proposals_reconciliation.json", "w") as f:
    json.dump(live_summary, f, indent=2)

