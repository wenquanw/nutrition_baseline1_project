
import os, argparse
import numpy as np
import torch
import torch.nn as nn
from models import MLPRegressor
from utils import ensure_dir, set_seed

def train_epoch(model, opt, crit, X, y, batch=64, device="cpu"):
    model.train()
    N = X.shape[0]
    idx = np.random.permutation(N)
    total = 0.0
    for i in range(0, N, batch):
        b = idx[i:i+batch]
        xb = torch.tensor(X[b], dtype=torch.float32, device=device)
        yb = torch.tensor(y[b], dtype=torch.float32, device=device)
        opt.zero_grad()
        pred = model(xb)
        loss = crit(pred, yb)
        loss.backward()
        opt.step()
        total += loss.item() * len(b)
    return total / N

@torch.no_grad()
def eval_epoch(model, crit, X, y, batch=256, device="cpu"):
    model.eval()
    N = X.shape[0]
    total = 0.0
    for i in range(0, N, batch):
        xb = torch.tensor(X[i:i+batch], dtype=torch.float32, device=device)
        yb = torch.tensor(y[i:i+batch], dtype=torch.float32, device=device)
        pred = model(xb)
        loss = crit(pred, yb)
        total += loss.item() * len(xb)
    return total / N

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--val-feats", dest="val_feats", required=True)
    ap.add_argument("--val-labels", dest="val_labels", required=True)
    ap.add_argument("--out", default="runs/exp_geommlp")
    ap.add_argument("--hidden", nargs="+", type=int, default=[64,32])
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--seed", type=int, default=2025)
    args = ap.parse_args()

    set_seed(args.seed)
    ensure_dir(args.out)

    X  = np.load(args.feats)
    y  = np.load(args.labels)
    Xv = np.load(args.val_feats)
    yv = np.load(args.val_labels)

    in_dim = X.shape[1]
    model = MLPRegressor(in_dim, tuple(args.hidden), args.dropout)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
    crit = nn.MSELoss()

    best = float("inf"); best_state = None; no_imp = 0
    log_path = os.path.join(args.out, "metrics.csv")
    with open(log_path, "w") as f:
        f.write("epoch,train_mse,val_mse
")
    for epoch in range(1, args.epochs+1):
        tr = train_epoch(model, opt, crit, X, y, device=device)
        va = eval_epoch(model, crit, Xv, yv, device=device)
        with open(log_path, "a") as f:
            f.write(f"{epoch},{tr:.6f},{va:.6f}\n")
        if va < best - 1e-8:
            best = va; best_state = model.state_dict(); no_imp = 0
        else:
            no_imp += 1
        if no_imp >= args.patience:
            break

    # save best
    if best_state is not None:
        model.load_state_dict(best_state)
    torch.save({
        "state_dict": model.state_dict(),
        "in_dim": in_dim,
        "hidden": list(args.hidden),
        "dropout": args.dropout
    }, os.path.join(args.out, "best.pt"))
    print(f"Done. Best val MSE = {best:.6f}. Saved to {args.out}/best.pt")

if __name__ == "__main__":
    main()
