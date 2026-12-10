"""Lab 5 — BVHs, measured (companion to Lesson 5 / step 05).

The lesson *predicts* "~7 boxes + 2-3 leaves ≈ 10-20 sphere tests instead of
490, ~30x less work". Here you instrument the traversal and find out — on the
exact scene and exact build algorithm of 05_bvh.cu.

Experiments
  5.1  Build three trees over the capstone scene: the course's median split,
       median split on CENTROID bounds, and binned SAH. Inspect the root split.
  5.2  Correctness: every BVH must return exactly the brute-force hit.
  5.3  Cost: boxes and spheres tested per ray, for camera rays and for
       first-bounce rays, with the course's traversal order and near-first.
  5.4  The giant ground sphere: what if it lives outside the BVH (as a plane
       would)?
  5.5  Heat maps of nodes visited per pixel (lesson 5 exercise 1).

Run:  python lab5_bvh.py          (~1-2 minutes; the traversal is scalar Python on
                                   purpose — it is line-for-line hit_bvh())
"""
import math
from dataclasses import dataclass

import numpy as np

from rtlab import (banner, camera_lookat, camera_rays, check, intersect_brute, save_image,
                   scatter, scene_rtiow)

LEAF = 4
INF = math.inf


@dataclass
class BVH:
    bmin: list
    bmax: list
    left: list
    right: list
    start: list
    count: list
    axis: list
    order: np.ndarray        # spheres are reordered: leaf i covers order[start:start+count]
    centers: list = None
    radii: list = None
    name: str = ""

    def finalize(self, scene):
        c = scene.center[self.order]
        r = scene.radius[self.order]
        self.centers = [tuple(map(float, x)) for x in c]
        self.radii = [float(x) for x in r]
        self.bmin = [tuple(map(float, x)) for x in self.bmin]
        self.bmax = [tuple(map(float, x)) for x in self.bmax]
        return self


def _bounds(lo, hi):
    return lo.min(axis=0), hi.max(axis=0)


def _area(bmin, bmax):
    e = np.maximum(np.asarray(bmax) - np.asarray(bmin), 0)
    return 2 * (e[0] * e[1] + e[1] * e[2] + e[2] * e[0])


def build(scene, method="course", leaf=LEAF, bins=16):
    """method: "course"   — 05_bvh.cu: longest axis of the PRIMITIVE bounds, median
                            center (nth_element);
               "centroid" — same, but the axis comes from the CENTROID bounds;
               "sah"      — binned surface-area heuristic over centroid bounds."""
    lo_all = scene.center - scene.radius[:, None]
    hi_all = scene.center + scene.radius[:, None]
    cen = scene.center
    nodes = dict(bmin=[], bmax=[], left=[], right=[], start=[], count=[], axis=[])
    order = np.arange(len(scene))

    def new_node():
        for k in nodes:
            nodes[k].append(None)
        return len(nodes["bmin"]) - 1

    def rec(start, count):
        idx = new_node()
        ids = order[start:start + count]
        bmin, bmax = _bounds(lo_all[ids], hi_all[ids])
        nodes["bmin"][idx], nodes["bmax"][idx] = bmin, bmax
        if count <= leaf:
            nodes["start"][idx], nodes["count"][idx] = start, count
            nodes["left"][idx] = nodes["right"][idx] = -1
            nodes["axis"][idx] = -1
            return idx
        if method == "course":
            ext = bmax - bmin
            # the exact tie-breaking of the C++ ternary
            axis = (0 if ext[0] > ext[2] else 2) if ext[0] > ext[1] else (1 if ext[1] > ext[2] else 2)
            mid = count // 2
        elif method == "centroid":
            cmin, cmax = cen[ids].min(axis=0), cen[ids].max(axis=0)
            axis = int(np.argmax(cmax - cmin))
            mid = count // 2
        elif method == "sah":
            axis, mid = _sah_split(ids, cen, lo_all, hi_all, bins)
        else:
            raise ValueError(method)
        key = cen[ids, axis]
        if method == "sah":
            perm = np.argsort(key, kind="stable")
        else:
            perm = np.argpartition(key, mid)       # nth_element: arbitrary order among ties
        order[start:start + count] = ids[perm]
        nodes["axis"][idx] = axis
        nodes["start"][idx] = nodes["count"][idx] = -1
        l = rec(start, mid)
        r = rec(start + mid, count - mid)
        nodes["left"][idx], nodes["right"][idx] = l, r
        return idx

    rec(0, len(scene))
    return BVH(**nodes, order=order, name=method).finalize(scene)


def _sah_split(ids, cen, lo_all, hi_all, bins):
    best = (INF, 0, len(ids) // 2)
    c = cen[ids]
    for axis in range(3):
        cmin, cmax = c[:, axis].min(), c[:, axis].max()
        if cmax - cmin < 1e-12:
            continue
        b = np.minimum(((c[:, axis] - cmin) / (cmax - cmin) * bins).astype(int), bins - 1)
        srt = np.argsort(c[:, axis], kind="stable")
        sorted_bins = b[srt]
        for k in range(1, bins):
            n_left = int(np.searchsorted(sorted_bins, k))
            if n_left == 0 or n_left == len(ids):
                continue
            L, R = ids[srt[:n_left]], ids[srt[n_left:]]
            aL = _area(*_bounds(lo_all[L], hi_all[L]))
            aR = _area(*_bounds(lo_all[R], hi_all[R]))
            cost = aL * len(L) + aR * len(R)
            if cost < best[0]:
                best = (cost, axis, n_left)
    return best[1], best[2]


# ----------------------------------------------------------------------------
# instrumented traversal — hit_bvh() of 05_bvh.cu, plus counters
# ----------------------------------------------------------------------------

def _slab(bmin, bmax, o, inv, t0, t1):
    for a in range(3):
        u = (bmin[a] - o[a]) * inv[a]
        v = (bmax[a] - o[a]) * inv[a]
        if u > v:
            u, v = v, u
        t0 = u if u > t0 else t0
        t1 = v if v < t1 else t1
    return t1 > t0


def _sphere(c, r, o, d, tmin, tmax):
    ocx, ocy, ocz = o[0] - c[0], o[1] - c[1], o[2] - c[2]
    a = d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
    hb = ocx * d[0] + ocy * d[1] + ocz * d[2]
    cc = ocx * ocx + ocy * ocy + ocz * ocz - r * r
    disc = hb * hb - a * cc
    if disc < 0:
        return None
    sq = math.sqrt(disc)
    root = (-hb - sq) / a
    if root < tmin or root > tmax:
        root = (-hb + sq) / a
        if root < tmin or root > tmax:
            return None
    return root


def traverse(bvh, o, d, tmin=1e-3, tmax=INF, near_first=False, skip=None):
    """Returns (t, original_sphere_index, boxes_tested, spheres_tested)."""
    inv = tuple((1.0 / x) if x != 0 else math.copysign(INF, x) for x in d)
    stack = [0]
    closest, best = tmax, -1
    boxes = spheres = 0
    L, R, S, C, AX = bvh.left, bvh.right, bvh.start, bvh.count, bvh.axis
    while stack:
        n = stack.pop()
        boxes += 1
        if not _slab(bvh.bmin[n], bvh.bmax[n], o, inv, tmin, closest):
            continue
        if C[n] >= 0:
            for i in range(S[n], S[n] + C[n]):
                if skip is not None and bvh.order[i] == skip:
                    continue
                spheres += 1
                t = _sphere(bvh.centers[i], bvh.radii[i], o, d, tmin, closest)
                if t is not None:
                    closest, best = t, i
        elif near_first and d[AX[n]] > 0:
            stack.append(R[n]); stack.append(L[n])      # left (lower coords) popped first
        else:
            stack.append(L[n]); stack.append(R[n])      # course order: right popped first
    return closest, (int(bvh.order[best]) if best >= 0 else -1), boxes, spheres


def sah_cost(bvh, c_trav=1.0, c_isect=1.0):
    a_root = _area(bvh.bmin[0], bvh.bmax[0])
    cost = 0.0
    for n in range(len(bvh.bmin)):
        a = _area(bvh.bmin[n], bvh.bmax[n]) / a_root
        cost += a * (c_isect * bvh.count[n] if bvh.count[n] >= 0 else c_trav)
    return cost


def depth_of_leaf_with(bvh, sphere):
    """Depth of the leaf that holds `sphere` (original index)."""
    pos = int(np.nonzero(bvh.order == sphere)[0][0])
    stack = [(0, 0)]
    while stack:
        n, dep = stack.pop()
        if bvh.count[n] >= 0:
            if bvh.start[n] <= pos < bvh.start[n] + bvh.count[n]:
                return dep
        else:
            stack += [(bvh.left[n], dep + 1), (bvh.right[n], dep + 1)]
    return -1


# ----------------------------------------------------------------------------
# rays that matter: camera rays and first-bounce rays of the real renderer
# ----------------------------------------------------------------------------

def sample_rays(scene, rng, W=96, H=54):
    cam = camera_lookat((13, 2, 3), (0, 0, 0), (0, 1, 0), 20, W / H, 0.1, 10.0)
    o, d, _ = camera_rays(cam, W, H, rng)
    t, s = intersect_brute(scene, o, d)
    hit = s >= 0
    p = o[hit] + t[hit][:, None] * d[hit]
    nd, _, alive, _ = scatter(scene, d[hit], p, s[hit], rng)
    return (o, d), (p[alive], nd[alive])


def exp_5_1(scene):
    banner("5.1  Three BVHs over the capstone scene")
    trees = {m: build(scene, m) for m in ("course", "centroid", "sah")}
    names = {0: "x", 1: "y", 2: "z"}
    for m, b in trees.items():
        L, R = b.left[0], b.right[0]
        print(f"  {m:8s}: {len(b.bmin):4d} nodes | root split axis {names[b.axis[0]]} | "
              f"ground sphere's leaf at depth {depth_of_leaf_with(b, 0):2d} | "
              f"SAH cost {sah_cost(b):7.1f}")
    b = trees["course"]
    ext = np.subtract(b.bmax[0], b.bmin[0])
    print(f"\n  Root box of the course BVH: extent {ext.round(1)} — the r=1000 ground sphere")
    print("  makes Y the 'longest axis'. Nearly every small sphere has center y = 0.2, so")
    print("  nth_element splits a pile of TIES: each child gets an arbitrary half of the")
    print("  field, and both children's boxes still cover the whole field.")
    for side, n in (("left ", b.left[0]), ("right", b.right[0])):
        e = np.subtract(b.bmax[n], b.bmin[n])
        print(f"    root.{side} box extent {e.round(1)}")
    check(b.axis[0] == 1, "the course's builder splits the root along Y")
    check(sah_cost(trees["sah"]) < 0.5 * sah_cost(b),
          "binned SAH builds a tree with less than half the expected traversal cost")
    return trees


def exp_5_2(scene, trees, rays):
    banner("5.2  Correctness: BVH hit == brute-force hit, ray by ray")
    o, d = rays
    t_ref, s_ref = intersect_brute(scene, o, d)
    for m, b in trees.items():
        mism = 0
        for k in range(len(o)):
            t, s, _, _ = traverse(b, tuple(o[k]), tuple(d[k]))
            if s != s_ref[k] or (s >= 0 and abs(t - t_ref[k]) > 1e-9 * max(1.0, t)):
                mism += 1
        check(mism == 0, f"{m:8s}: {len(o)} rays, {mism} mismatches")


def exp_5_3(scene, trees, prim, sec):
    banner("5.3  Measured cost per ray (brute force = %d sphere tests)" % len(scene))
    print("  builder  | order      | camera rays: boxes spheres  speed-up | bounce rays: boxes spheres  speed-up")
    stats = {}
    for m, b in trees.items():
        for near in (False, True):
            row = []
            for (o, d) in (prim, sec):
                bx = sp = 0
                for k in range(len(o)):
                    _, _, nb, ns = traverse(b, tuple(o[k]), tuple(d[k]), near_first=near)
                    bx += nb; sp += ns
                bx, sp = bx / len(o), sp / len(o)
                row.append((bx, sp, len(scene) / (bx + sp)))
            stats[(m, near)] = row
            (b1, s1, x1), (b2, s2, x2) = row
            print(f"  {m:8s} | {'near-first' if near else 'course':10s} | {b1:11.1f} {s1:7.1f} {x1:8.1f}x |"
                  f" {b2:11.1f} {s2:7.1f} {x2:8.1f}x")
    course = stats[("course", False)]
    best = stats[("sah", True)]
    check(course[0][0] > 3 * 7, f"the course's BVH tests {course[0][0]:.0f} boxes per camera ray, "
          "not the '~7' of lesson 5 §5.4 (its 10-20 sphere tests do hold)")
    check(course[0][2] < 15, f"overall work drops ~{course[0][2]:.0f}x, not '~30x'")
    check(best[0][2] > 2 * course[0][2],
          "SAH + near-first traversal more than doubles the course's speed-up")
    print("""  Speed-up here = (brute-force sphere tests) / (boxes + spheres tested): a
  test-count model that treats a box test and a sphere test as equal cost.
  Time it on the GPU with 05_bvh.exe to calibrate the model — divergence and
  memory latency make the real ratio smaller than the count ratio.""")
    return stats


def exp_5_4(scene, rng, prim, stats):
    banner("5.4  Take the ground out of the tree (treat it like a plane)")
    small = scene.subset(np.arange(1, len(scene)))
    o, d = prim
    res = {}
    for m in ("course", "sah"):
        b = build(small, m)
        sp = bx = 0
        for k in range(len(o)):
            _, _, nb, ns = traverse(b, tuple(o[k]), tuple(d[k]), near_first=True)
            bx += nb; sp += ns
        res[m] = (bx / len(o), sp / len(o) + 1)       # +1: the ground test every ray pays
        print(f"  {m:8s} without ground: {res[m][0]:5.1f} boxes + {res[m][1]:5.1f} spheres per camera ray")
    with_ground = sum(stats[("course", True)][0][:2])
    without = sum(res["course"])
    check(without < 0.65 * with_ground,
          f"removing ONE sphere cuts the median-split BVH's work from {with_ground:.0f} to {without:.0f} tests/ray")
    print("  Lesson: one huge primitive among small ones wrecks object-median splits —")
    print("  choosing the axis from centroid bounds (5.1) does not help here; SAH does.")
    print("  Real engines keep ground planes / terrain in their own BLAS (lesson 6's TLAS).")


def exp_5_5(scene, trees, rng):
    banner("5.5  Heat map: boxes tested per camera ray (exercise 1 of lesson 5)")
    W, H = 160, 90
    cam = camera_lookat((13, 2, 3), (0, 0, 0), (0, 1, 0), 20, W / H, 0.0, 10.0)
    o, d, _ = camera_rays(cam, W, H)
    maps = {}
    for m in ("course", "sah"):
        cnt = np.array([traverse(trees[m], tuple(o[k]), tuple(d[k]), near_first=(m == "sah"))[2]
                        for k in range(len(o))], float).reshape(H, W)
        maps[m] = cnt
    vmax = max(c.max() for c in maps.values())
    for m, cnt in maps.items():
        x = cnt / vmax
        img = np.stack([np.clip(1.5 * x, 0, 1), np.clip(1.5 * x - 0.5, 0, 1),
                        np.clip(3 * x - 2, 0, 1)], axis=-1)      # black-red-yellow-white
        print(f"  {m:8s}: mean {cnt.mean():6.1f}, max {cnt.max():4.0f} boxes per pixel")
        save_image(f"lab5_heatmap_{m}", img, transfer=None)


def main():
    rng = np.random.default_rng(5)
    scene = scene_rtiow()
    trees = exp_5_1(scene)
    prim, sec = sample_rays(scene, rng)
    print(f"\n  ray sample: {len(prim[0])} camera rays, {len(sec[0])} first-bounce rays")
    exp_5_2(scene, trees, (np.concatenate([prim[0][:1500], sec[0][:1500]]),
                           np.concatenate([prim[1][:1500], sec[1][:1500]])))
    stats = exp_5_3(scene, trees, prim, sec)
    exp_5_4(scene, rng, prim, stats)
    exp_5_5(scene, trees, rng)


if __name__ == "__main__":
    main()
