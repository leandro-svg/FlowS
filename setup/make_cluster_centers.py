# Derive a K-anchor intention-point file (K = 16 or 32) from cluster_64_center_dict.pkl by
# running seeded k-means per object type. The output format is {type: np.ndarray[K, 2]}.
#   python setup/make_cluster_centers.py --k 32 --dst data/waymo/cluster_32_center_dict.pkl

import argparse
import pickle

import numpy as np


def kmeans_pp_init(points: np.ndarray, k: int, rng: np.random.RandomState) -> np.ndarray:
    """Deterministic k-means++ initialization (seeded RandomState)."""
    n = points.shape[0]
    centers = np.empty((k, points.shape[1]), dtype=np.float64)
    first = rng.randint(n)
    centers[0] = points[first]
    closest_sq = ((points - centers[0]) ** 2).sum(axis=1)
    for i in range(1, k):
        total = closest_sq.sum()
        if total <= 0.0:
            # degenerate: duplicate points; pick uniformly
            idx = rng.randint(n)
        else:
            probs = closest_sq / total
            idx = rng.choice(n, p=probs)
        centers[i] = points[idx]
        closest_sq = np.minimum(closest_sq, ((points - centers[i]) ** 2).sum(axis=1))
    return centers


def kmeans(points: np.ndarray, k: int, seed: int = 0, n_iter: int = 300) -> np.ndarray:
    """Plain Lloyd k-means, deterministic under fixed seed. points: [N, 2]."""
    assert points.ndim == 2 and points.shape[0] >= k, \
        f"need at least k={k} points, got {points.shape}"
    rng = np.random.RandomState(seed)
    pts = points.astype(np.float64)
    centers = kmeans_pp_init(pts, k, rng)

    for _ in range(n_iter):
        d2 = ((pts[:, None, :] - centers[None, :, :]) ** 2).sum(axis=-1)  # [N, k]
        assign = d2.argmin(axis=1)
        new_centers = centers.copy()
        for j in range(k):
            members = pts[assign == j]
            if len(members) == 0:
                # re-seed empty cluster at the point farthest from its center
                far = d2.min(axis=1).argmax()
                new_centers[j] = pts[far]
            else:
                new_centers[j] = members.mean(axis=0)
        if np.allclose(new_centers, centers, atol=1e-9):
            centers = new_centers
            break
        centers = new_centers
    return centers


def main():
    parser = argparse.ArgumentParser(description='Derive a K-cluster intention-point dict '
                                                 'from an existing (larger) cluster dict.')
    parser.add_argument('--src', type=str, default='data/waymo/cluster_64_center_dict.pkl',
                        help='source cluster dict pkl (per-type centers)')
    parser.add_argument('--dst', type=str, default='data/waymo/cluster_32_center_dict.pkl',
                        help='output pkl path')
    parser.add_argument('--k', type=int, default=32, help='target number of clusters per type')
    parser.add_argument('--seed', type=int, default=0, help='k-means seed (keep 0 for the paper)')
    args = parser.parse_args()

    with open(args.src, 'rb') as f:
        src_dict = pickle.load(f)
    assert isinstance(src_dict, dict), f"expected dict, got {type(src_dict)}"

    out_dict = {}
    for obj_type, centers in src_dict.items():
        arr = np.asarray(centers)
        src_dtype = arr.dtype
        src_shape = arr.shape
        pts = arr.reshape(-1, 2)  # mirrors build_motion_query's .view(-1, 2)
        new_centers = kmeans(pts, args.k, seed=args.seed)
        # sort by angle-then-radius for a stable, readable ordering
        order = np.lexsort((np.hypot(new_centers[:, 0], new_centers[:, 1]),
                            np.arctan2(new_centers[:, 1], new_centers[:, 0])))
        new_centers = new_centers[order]
        out_dict[obj_type] = new_centers.astype(src_dtype)
        print(f"{obj_type!r}: {src_shape} {src_dtype} -> {out_dict[obj_type].shape} "
              f"{out_dict[obj_type].dtype}  (xy range x:[{new_centers[:,0].min():.1f},"
              f"{new_centers[:,0].max():.1f}] y:[{new_centers[:,1].min():.1f},"
              f"{new_centers[:,1].max():.1f}])")

    with open(args.dst, 'wb') as f:
        pickle.dump(out_dict, f)
    print(f"wrote {args.dst} with keys {list(out_dict.keys())}")


if __name__ == '__main__':
    main()
