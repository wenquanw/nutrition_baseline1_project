
import os, glob, csv
import numpy as np
from PIL import Image

def _to_float32(img):
    arr = np.asarray(img)
    if arr.dtype == np.uint8:
        arr = arr.astype(np.float32) / 255.0
    else:
        arr = arr.astype(np.float32)
    return arr

def list_dishes(data_root: str):
    items = []
    for d in sorted(glob.glob(os.path.join(data_root, "dish_*"))):
        if os.path.isdir(d):
            items.append(os.path.basename(d))
    return items

def read_csv_labels(csv_path: str):
    labels = {}
    with open(csv_path, "r", newline="") as f:
        for row in csv.reader(f):
            if len(row) < 2: 
                continue
            k, v = row[0].strip(), row[1].strip()
            if k.lower().startswith("dish"):
                try:
                    labels[k] = float(v)
                except:
                    pass
    return labels

def load_rgb(path_rgb: str):
    return _to_float32(Image.open(path_rgb).convert("RGB"))  # H,W,3 in [0,1]

def load_depth(path_depth: str, unit: str = "millimeters"):
    """Load depth map from PNG or NPY. 
    unit: 'millimeters' or 'meters'.
    Returns float32 depth in meters.
    """
    if path_depth.endswith(".npy"):
        depth = np.load(path_depth).astype(np.float32)
    else:
        depth = np.asarray(Image.open(path_depth)).astype(np.float32)
    if unit == "millimeters":
        depth = depth / 1000.0
    elif unit == "meters":
        pass
    else:
        raise ValueError("unit must be 'millimeters' or 'meters'")
    return depth  # H,W in meters

def default_paths(data_root: str, dish_id: str):
    d = os.path.join(data_root, dish_id)
    return {
        "rgb": os.path.join(d, "rgb.png"),
        "depth_raw_png": os.path.join(d, "depth_raw.png"),
        "depth_raw_npy": os.path.join(d, "depth_raw.npy"),
        "depth_color": os.path.join(d, "depth_color.png"),
    }
