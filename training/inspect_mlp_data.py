import torch
import os

base_dir = r"C:\Users\Admin\Documents\Module4_AIReturn"
p1 = os.path.join(base_dir, "training", "dataset_features.pt")
p2 = os.path.join(base_dir, "training", "dataset_features_group_aware.pt")

for p in [p1, p2]:
    if os.path.exists(p):
        d = torch.load(p, weights_only=False, map_location="cpu")
        print("=== File:", os.path.basename(p))
        print("Keys:", d.keys())
        if "features" in d:
            print("Features shape:", d["features"].shape)
        if "labels" in d:
            print("Labels bincount:", torch.bincount(d["labels"]))
        if "class_names" in d:
            print("Class names:", d["class_names"])
