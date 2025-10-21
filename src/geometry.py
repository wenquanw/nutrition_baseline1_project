
import numpy as np
from scipy import ndimage

def fit_plane_from_points(pts):
    # pts: (N,3) with columns (x,y,z)
    # Solve for plane ax + by + cz + d = 0, normalized
    A = np.c_[pts[:,0], pts[:,1], np.ones(len(pts))]
    # z = m1*x + m2*y + m3
    m, _, _, _ = np.linalg.lstsq(A, pts[:,2], rcond=None)
    # Convert to ax+by+cz+d=0 form: z - m1*x - m2*y - m3 = 0
    a, b, d = -m[0], -m[1], -m[2]
    c = 1.0
    # normalize
    norm = np.sqrt(a*a + b*b + c*c) + 1e-8
    return a/norm, b/norm, c/norm, d/norm

def ransac_plane(depth_m, iters=600, inlier_thresh=0.004):
    """Depth in meters. inlier_thresh in meters, e.g., 0.004 means 4 mm."""
    H, W = depth_m.shape
    ys, xs = np.mgrid[0:H, 0:W]
    xyz = np.stack([xs.reshape(-1), ys.reshape(-1), depth_m.reshape(-1)], axis=1)

    # mask valid (depth > 0)
    valid = np.isfinite(xyz[:,2]) & (xyz[:,2] > 0)
    xyz = xyz[valid]

    if xyz.shape[0] < 100:
        # fallback: plane via least squares
        return fit_plane_from_points(xyz)

    best_inliers = -1
    best_plane = None

    rng = np.random.default_rng(42)
    for _ in range(iters):
        if xyz.shape[0] > 200:
            idx = rng.choice(xyz.shape[0], size=200, replace=False)
        else:
            idx = rng.choice(xyz.shape[0], size=min(30, xyz.shape[0]), replace=False)
        sample = xyz[idx]
        a,b,c,d = fit_plane_from_points(sample)
        # distance of all to plane
        dist = np.abs(a*xyz[:,0] + b*xyz[:,1] + c*xyz[:,2] + d)
        inliers = (dist < inlier_thresh).sum()
        if inliers > best_inliers:
            best_inliers = inliers
            best_plane = (a,b,c,d)
    return best_plane

def signed_height_map(depth_m, plane):
    """Height above plane for each pixel (approx using pixel coords as x,y)."""
    a,b,c,d = plane
    H,W = depth_m.shape
    ys, xs = np.mgrid[0:H, 0:W]
    # signed distance (plane normalized)
    h = (a*xs + b*ys + c*depth_m + d)
    return h.astype(np.float32)

def segment_food(depth_m, plane, height_thresh_mm=8, morph_radius=2):
    h = signed_height_map(depth_m, plane)
    mask = (h > (height_thresh_mm/1000.0)).astype(np.uint8)

    if morph_radius > 0:
        struct = ndimage.generate_binary_structure(2,1)
        mask = ndimage.binary_opening(mask, structure=struct, iterations=morph_radius).astype(np.uint8)
        mask = ndimage.binary_closing(mask, structure=struct, iterations=1).astype(np.uint8)

    # keep largest component
    labeled, n = ndimage.label(mask)
    if n >= 1:
        sizes = ndimage.sum(mask, labeled, index=range(1, n+1))
        largest = (np.argmax(sizes)+1)
        mask = (labeled == largest).astype(np.uint8)
    return h, mask

def volume_area_stats(depth_m, plane, mask):
    h = signed_height_map(depth_m, plane)
    h_pos = np.clip(h, 0, None) * mask  # only above plane
    # pixel area unknown => use 1.0 as relative unit; model learns scale
    V = float(h_pos.sum())     # "relative volume"
    A = float(mask.sum())      # "relative area"
    vals = h_pos[mask==1]
    if vals.size == 0:
        vals = np.array([0.0], dtype=np.float32)
    stats = {
        "mean_h": float(vals.mean()),
        "median_h": float(np.median(vals)),
        "std_h": float(vals.std() + 1e-8),
        "p95_h": float(np.percentile(vals, 95)),
        "p99_h": float(np.percentile(vals, 99)),
        "max_h": float(vals.max()),
    }
    # simple compactness using boundary length
    from scipy.ndimage import binary_erosion
    boundary = mask.astype(bool) ^ binary_erosion(mask.astype(bool))
    perim = float(boundary.sum())
    stats["compactness"] = float(A / (perim**2 + 1e-8))
    stats["perimeter_over_area"] = float(perim / (A + 1e-8))
    return V, A, stats
