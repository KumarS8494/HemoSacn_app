import torch
import pandas as pd

CKPT = "models/best_multimodal_EB0_model.pth"
NORM_CSV = "result/tabular_norm.csv"   # only read here, once — never by the app

ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
norm = pd.read_csv(NORM_CSV)           # columns: col, mean, std
ckpt["tabular_norm"] = {r["col"]: [float(r["mean"]), float(r["std"])] for _, r in norm.iterrows()}
torch.save(ckpt, CKPT)
print("Embedded tabular_norm into", CKPT)
for k, v in ckpt["tabular_norm"].items():
    print(f"  {k}: mean={v[0]:.4f}, std={v[1]:.4f}")