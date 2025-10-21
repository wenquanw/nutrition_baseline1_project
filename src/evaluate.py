
import os, argparse, numpy as np, torch, pandas as pd, json
from models import MLPRegressor

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", required=True, help="cache/feats_test.npy")
    ap.add_argument("--ids", required=True, help="cache/ids_test.txt")
    ap.add_argument("--norm", required=True, help="cache/feats_norm.json")
    ap.add_argument("--ckpt", required=True, help="runs/.../best.pt")
    ap.add_argument("--out", required=True, help="submissions/submission.csv")
    args = ap.parse_args()

    X = np.load(args.feats)
    with open(args.norm, "r") as f:
        norm = json.load(f)
    in_dim = X.shape[1]
    ckpt = torch.load(args.ckpt, map_location="cpu")
    model = MLPRegressor(in_dim, tuple(ckpt.get("hidden", [64,32])), ckpt.get("dropout", 0.1))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    with torch.no_grad():
        preds = model(torch.tensor(X, dtype=torch.float32)).numpy()

    with open(args.ids, "r") as f:
        ids = [x.strip() for x in f if x.strip()]

    assert len(ids) == len(preds), "IDs and predictions length mismatch"
    df = pd.DataFrame({"ID": ids, "Value": preds.astype(float)})
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Wrote submission to {args.out}")

if __name__ == "__main__":
    main()
