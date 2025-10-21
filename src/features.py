
import os, argparse, json
import numpy as np
from collections import OrderedDict
from datasets import list_dishes, default_paths, read_csv_labels, load_rgb, load_depth
from geometry import ransac_plane, segment_food, volume_area_stats
from utils import ensure_dir, save_json

def gray_hist(img_rgb, mask=None, bins=16):
    # img_rgb: H,W,3 in [0,1]
    gray = (0.299*img_rgb[...,0] + 0.587*img_rgb[...,1] + 0.114*img_rgb[...,2]).astype(np.float32)
    if mask is not None:
        gray = gray[mask==1]
    hist, _ = np.histogram(gray, bins=bins, range=(0.0,1.0), density=True)
    return hist.astype(np.float32)

def simple_lbp(gray, mask=None):
    # Minimal uniform-like LBP (P=8,R=1), returns 10-bin histogram
    H,W = gray.shape
    vals = []
    for y in range(1,H-1):
        for x in range(1,W-1):
            if mask is not None and mask[y,x] == 0:
                continue
            c = gray[y,x]
            code = 0
            code |= (gray[y-1,x-1] > c) << 7
            code |= (gray[y-1,x  ] > c) << 6
            code |= (gray[y-1,x+1] > c) << 5
            code |= (gray[y  ,x+1] > c) << 4
            code |= (gray[y+1,x+1] > c) << 3
            code |= (gray[y+1,x  ] > c) << 2
            code |= (gray[y+1,x-1] > c) << 1
            code |= (gray[y  ,x-1] > c) << 0
            vals.append(code)
    if len(vals) == 0:
        return np.zeros((10,), dtype=np.float32)
    def transitions(b):
        s = ((b<<1) | (b>>7)) & 0xFF
        return bin((b ^ s) & 0xFF).count("1")
    bins = [0]*10
    for v in vals:
        t = transitions(v)
        if t <= 2:
            ones = bin(v).count("1")
            idx = min(8, ones)
            bins[idx] += 1
        else:
            bins[9] += 1
    arr = np.asarray(bins, dtype=np.float32)
    arr /= (arr.sum() + 1e-8)
    return arr

def make_features_for_dish(data_root, dish_id, depth_unit="millimeters", height_thresh_mm=8, morph_radius=2, with_lbp=True, gray_bins=16):
    paths = default_paths(data_root, dish_id)
    if os.path.exists(paths["depth_raw_png"]):
        depth = load_depth(paths["depth_raw_png"], unit=depth_unit)
    elif os.path.exists(paths["depth_raw_npy"]):
        depth = load_depth(paths["depth_raw_npy"], unit=depth_unit)
    else:
        raise FileNotFoundError(f"No depth found for {dish_id}")
    rgb = load_rgb(paths["rgb"])

    plane = ransac_plane(depth, iters=600, inlier_thresh=0.004)  # 4mm
    h, mask = segment_food(depth, plane, height_thresh_mm=height_thresh_mm, morph_radius=morph_radius)
    V, A, stats = volume_area_stats(depth, plane, mask)

    # geometry features
    feats = OrderedDict()
    feats["volume"] = V
    feats["area"] = A
    for k,v in stats.items():
        feats[k] = v
    feats["log1p_volume"] = np.log1p(max(V,0.0))
    feats["ratio_V_over_A"] = V / (A + 1e-8)

    # texture features (within mask)
    gray = (0.299*rgb[...,0] + 0.587*rgb[...,1] + 0.114*rgb[...,2]).astype(np.float32)
    # apply mask
    hist = gray_hist(rgb, mask=mask, bins=gray_bins)
    for i, val in enumerate(hist):
        feats[f"gray_hist_{i}"] = float(val)
    if with_lbp:
        lbp = simple_lbp(gray, mask=mask)
        for i, val in enumerate(lbp):
            feats[f"lbp_{i}"] = float(val)

    return feats, {"plane": plane, "mask": mask}

def standardize(train_X, X):
    mean = train_X.mean(axis=0)
    std = train_X.std(axis=0) + 1e-8
    return (X - mean) / std, mean, std

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out-dir", default="cache")
    ap.add_argument("--split", nargs=3, type=float, default=[0.7,0.15,0.15])
    ap.add_argument("--depth-unit", choices=["millimeters","meters"], default="millimeters")
    ap.add_argument("--height-thresh-mm", type=float, default=8.0)
    ap.add_argument("--morph-radius", type=int, default=2)
    ap.add_argument("--gray-bins", type=int, default=16)
    ap.add_argument("--with-lbp", action="store_true")
    args = ap.parse_args()

    ensure_dir(args.out_dir)

    dishes = list_dishes(args.data_root)
    labels = read_csv_labels(args.csv)
    dish_ids = [d for d in dishes if d in labels]

    # simple deterministic split
    N = len(dish_ids)
    n_train = int(N*args.split[0])
    n_val   = int(N*args.split[1])
    train_ids = dish_ids[:n_train]
    val_ids   = dish_ids[n_train:n_train+n_val]
    test_ids  = dish_ids[n_train+n_val:]

    # write id files
    for name, arr in [("train", train_ids), ("val", val_ids), ("test", test_ids)]:
        with open(os.path.join(args.out_dir, f"ids_{name}.txt"), "w") as f:
            for x in arr: f.write(x+"\n")

    # extract features
    def extract_batch(ids):
        X_list, y_list = [], []
        keys = None
        for did in ids:
            feats, _vis = make_features_for_dish(
                args.data_root, did,
                depth_unit=args.depth_unit,
                height_thresh_mm=args.height_thresh_mm,
                morph_radius=args.morph_radius,
                with_lbp=args.with_lbp,
                gray_bins=args.gray_bins
            )
            if keys is None:
                keys = list(feats.keys())
            X_list.append([feats[k] for k in keys])
            y_list.append(labels.get(did, np.nan))
        X = np.asarray(X_list, dtype=np.float32)
        y = np.asarray(y_list, dtype=np.float32)
        return keys, X, y

    keys, Xtr, ytr = extract_batch(train_ids)
    _,   Xva, yva = extract_batch(val_ids)
    # test has no labels in CSV; we still compute features; ignore y
    _, Xte, _ = extract_batch(test_ids)

    # standardize using train only
    Xtr_s, mean, std = standardize(Xtr, Xtr)
    Xva_s = (Xva - mean) / std
    Xte_s = (Xte - mean) / std

    # save
    np.save(os.path.join(args.out_dir, "feats_train.npy"), Xtr_s)
    np.save(os.path.join(args.out_dir, "labels_train.npy"), ytr)
    np.save(os.path.join(args.out_dir, "feats_val.npy"), Xva_s)
    np.save(os.path.join(args.out_dir, "labels_val.npy"), yva)
    np.save(os.path.join(args.out_dir, "feats_test.npy"), Xte_s)

    norm = {"mean": mean.tolist(), "std": std.tolist(), "keys": keys}
    save_json(norm, os.path.join(args.out_dir, "feats_norm.json"))
    print(f"Saved features with {len(keys)} dims. Train/Val/Test: {Xtr_s.shape[0]}/{Xva_s.shape[0]}/{Xte_s.shape[0]}")

if __name__ == "__main__":
    main()
