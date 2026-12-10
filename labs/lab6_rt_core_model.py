"""Lab 6 — What the RT core does, modelled in software (Lesson 6).

You cannot program an RT core directly, but you can reproduce the decisions
its designers (and OptiX's) made — and see why they made them.

Experiments
  6.1  Ray/triangle in float32: Möller–Trumbore vs the watertight algorithm
       (Woop, Benthin & Wald, JCGT 2013). Shoot rays *exactly* at the edge
       two triangles share. How many fall through the crack?
  6.2  "Tessellate the spheres": how many triangles does it take to match
       the analytic sphere, and what does it cost for the capstone scene?
       (Lesson 6 §6.4 — and why OptiX ships built-in spheres.)
  6.3  Two-level acceleration structures: one sphere BLAS, 477 instances
       in a TLAS. Same hits as the flattened mesh, at a fraction of the memory.

Run:  python lab6_rt_core_model.py
"""
import numpy as np

from rtlab import banner, check, intersect_brute, normalize, scene_rtiow, Scene, LAMBERT

f32 = np.float32


def cross(a, b):
    return np.cross(a, b)


def dot(a, b):
    return np.einsum("...i,...i->...", a, b)


# ----------------------------------------------------------------------------
# 6.1 watertightness
# ----------------------------------------------------------------------------

def moller_trumbore(o, d, v0, v1, v2, dtype=f32):
    o, d = o.astype(dtype), d.astype(dtype)
    v0, v1, v2 = (np.asarray(v, dtype) for v in (v0, v1, v2))
    e1, e2 = v1 - v0, v2 - v0
    p = cross(d, e2)
    det = dot(e1, p)
    inv = dtype(1) / det
    s = o - v0
    u = dot(s, p) * inv
    q = cross(s, e1)
    v = dot(d, q) * inv
    t = dot(e2, q) * inv
    return (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0)


def watertight(o, d, v0, v1, v2):
    """Woop/Benthin/Wald 2013, float32 with float64 fallback on exact zeros."""
    o, d = o.astype(f32), d.astype(f32)
    n = len(o)
    kz = np.argmax(np.abs(d), axis=1)
    kx = (kz + 1) % 3
    ky = (kx + 1) % 3
    flip = d[np.arange(n), kz] < 0
    kx, ky = np.where(flip, ky, kx), np.where(flip, kx, ky)
    r = np.arange(n)
    dz = d[r, kz]
    Sx, Sy = d[r, kx] / dz, d[r, ky] / dz

    def edge_fns(dt):
        P = []
        for v in (v0, v1, v2):
            a = (np.asarray(v, dt) - o.astype(dt))
            P.append((a[r, kx] - Sx.astype(dt) * a[r, kz], a[r, ky] - Sy.astype(dt) * a[r, kz]))
        (Ax, Ay), (Bx, By), (Cx, Cy) = P
        return Cx * By - Cy * Bx, Ax * Cy - Ay * Cx, Bx * Ay - By * Ax

    U, V, W = edge_fns(f32)
    zero = (U == 0) | (V == 0) | (W == 0)
    if zero.any():
        U64, V64, W64 = edge_fns(np.float64)
        U, V, W = (np.where(zero, x64, x.astype(np.float64)) for x, x64 in ((U, U64), (V, V64), (W, W64)))
    miss = ((U < 0) | (V < 0) | (W < 0)) & ((U > 0) | (V > 0) | (W > 0))
    return ~miss & ((U + V + W) != 0)


def exp_6_1(rng):
    banner("6.1  Cracks: rays aimed exactly at the edge two triangles share (float32)")
    # a tilted quad far from the origin, split along its diagonal A-C
    A = np.array([103.17, -20.31, -401.9])
    B = A + np.array([7.3, 0.9, -2.2])
    C = A + np.array([6.1, 5.7, 1.3])
    D = A + np.array([-1.2, 4.8, 3.5])
    n = 200_000
    s = rng.uniform(0.01, 0.99, n)     # stay away from the quad's outer corners, where a
    P = A + s[:, None] * (C - A)       # miss is legitimate; these points are ON the shared edge
    O = P + normalize(rng.standard_normal((n, 3))) * 50.0
    O = np.where((dot(O - A, np.cross(B - A, C - A)) < 0)[:, None], 2 * P - O, O)
    Dd = P - O
    for name, fn in (("Möller–Trumbore", moller_trumbore), ("watertight", watertight)):
        h1 = fn(O, Dd, A, B, C)
        h2 = fn(O, Dd, A, C, D)
        leak = np.mean(~h1 & ~h2)
        both = np.mean(h1 & h2)
        print(f"  {name:16s}: fell through the crack {leak:7.3%} | hit both triangles {both:6.2%}")
        if name == "watertight":
            check(leak == 0, "watertight test: no ray leaks through a shared edge")
        else:
            check(leak > 0, "Möller–Trumbore in float32 lets rays through shared edges")
    print("""  A leaking edge is a "sparkle" of background through a closed mesh and,
  worse, a light leak in a path tracer. Hardware traversal is designed to be
  watertight and conservative; NVIDIA has not published the RT core's exact
  test, so lesson 6's 'Möller–Trumbore-style' is a guess — say 'watertight'.""")


# ----------------------------------------------------------------------------
# 6.2 tessellated spheres
# ----------------------------------------------------------------------------

def icosphere(level):
    t = (1 + 5 ** 0.5) / 2
    V = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t),
         (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    F = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4),
         (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8),
         (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    V = [np.array(v, float) / np.linalg.norm(v) for v in V]
    for _ in range(level):
        cache, F2 = {}, []

        def mid(i, j):
            key = (min(i, j), max(i, j))
            if key not in cache:
                m = V[i] + V[j]
                V.append(m / np.linalg.norm(m))
                cache[key] = len(V) - 1
            return cache[key]

        for a, b, c in F:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            F2 += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        F = F2
    return np.array(V), np.array(F)


def mesh_hit(o, d, V, F):
    """Closest-hit t of rays vs a triangle soup (float64 MT, vectorised)."""
    v0, v1, v2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    e1, e2 = v1 - v0, v2 - v0
    best = np.full(len(o), np.inf)
    for k in range(0, len(F), 256):
        sl = slice(k, k + 256)
        p = np.cross(d[:, None, :], e2[None, sl])
        det = dot(e1[None, sl], p)
        with np.errstate(divide="ignore", invalid="ignore"):
            inv = 1 / det
            s = o[:, None, :] - v0[None, sl]
            u = dot(s, p) * inv
            q = np.cross(s, e1[None, sl])
            v = dot(d[:, None, :], q) * inv
            t = dot(e2[None, sl], q) * inv
        ok = (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-6) & np.isfinite(t)
        t = np.where(ok, t, np.inf).min(axis=1)
        best = np.minimum(best, t)
    return best


def exp_6_2(rng):
    banner("6.2  How many triangles make a sphere?")
    n = 20_000
    o = np.zeros((n, 3)) + np.array([0, 0, 5.0])
    tgt = rng.uniform(-1.1, 1.1, (n, 2))
    d = np.c_[tgt, np.full(n, -5.0)]
    sph = Scene(np.zeros((1, 3)), np.array([1.0]), np.array([LAMBERT]), np.ones((1, 3)))
    t_ref, s_ref = intersect_brute(sph, o, d, tmin=1e-6)
    hit_ref = s_ref >= 0
    print("  level | triangles | silhouette disagreement | max depth error (r = 1) | bytes for 477 spheres*")
    rows = []
    for level in range(0, 5):
        V, F = icosphere(level)
        t = mesh_hit(o, d, V, F)
        hit = np.isfinite(t)
        disagree = np.mean(hit != hit_ref)
        both = hit & hit_ref
        derr = np.max(np.abs(t[both] - t_ref[both]) * np.linalg.norm(d[both], axis=1))
        mem = 477 * len(F) * 3 * 3 * 4                     # flattened float32 vertices
        rows.append((level, len(F), disagree, derr))
        print(f"  {level:5d} | {len(F):9d} | {disagree:23.2%} | {derr:23.4f} | {mem / 2**20:8.1f} MiB")
    print("  * triangle soup, float32, before the BVH itself (typically 1-2x more).")
    check(rows[3][3] > 1e-3, "even 1,280 triangles per sphere leave a visible depth/normal error")
    print("""  Lesson 6 §6.4 says 'in OptiX you'd tessellate them'. You need not, and should
  not: OptiX has had custom primitives (AABB in the BVH + your __intersection__
  program — traversal still on the RT core) since 7.0, and BUILT-IN spheres
  (OPTIX_PRIMITIVE_TYPE_SPHERE) since 7.5. The step-05 sphere test ports as-is.""")


# ----------------------------------------------------------------------------
# 6.3 two-level acceleration structure
# ----------------------------------------------------------------------------

def exp_6_3(rng):
    banner("6.3  TLAS/BLAS: one sphere mesh, 477 instances")
    scene = scene_rtiow()
    V, F = icosphere(2)                                    # BLAS: 320 triangles
    m = len(scene)
    # world rays (a few camera-like rays at the field)
    n = 400
    o = np.tile([13.0, 2.0, 3.0], (n, 1))
    d = normalize(np.c_[rng.uniform(-6, 6, n), rng.uniform(-0.6, 1.2, n), rng.uniform(-4, 4, n)]
                  - o)
    # flattened: transform every vertex into world space (what "no instancing" costs)
    t_flat = np.full(n, np.inf)
    for i in range(m):
        Vw = V * scene.radius[i] + scene.center[i]
        t_flat = np.minimum(t_flat, mesh_hit(o, d, Vw, F))
    # instanced: transform the RAY into each instance's object space instead
    # (here the transform is scale+translate; t is invariant because we do not
    # renormalise the object-space direction — exactly what OptiX does)
    lo = scene.center - scene.radius[:, None]
    hi = scene.center + scene.radius[:, None]
    t_inst = np.full(n, np.inf)
    for k in range(n):
        inv = 1 / d[k]
        a, b = (lo - o[k]) * inv, (hi - o[k]) * inv
        t0 = np.minimum(a, b).max(axis=1)
        t1 = np.maximum(a, b).min(axis=1)
        cand = np.nonzero((t1 > np.maximum(t0, 0)))[0]      # TLAS: instance boxes hit
        for i in cand:
            oo = (o[k] - scene.center[i]) / scene.radius[i]
            dd = d[k] / scene.radius[i]
            t_inst[k] = min(t_inst[k], mesh_hit(oo[None], dd[None], V, F)[0])
    finite = np.isfinite(t_flat)
    same = np.array_equal(finite, np.isfinite(t_inst)) and np.allclose(t_flat[finite], t_inst[finite], rtol=1e-9)
    mem_flat = m * len(F) * 9 * 4
    mem_inst = len(V) * 3 * 4 + len(F) * 3 * 4 + m * (12 * 4 + 16)   # BLAS + 3x4 transforms
    print(f"  {np.count_nonzero(finite)}/{n} rays hit; instanced == flattened: {same}")
    print(f"  geometry memory: flattened {mem_flat / 2**20:.2f} MiB vs instanced {mem_inst / 2**10:.1f} KiB "
          f"({mem_flat / mem_inst:.0f}x smaller)")
    check(same, "transforming the ray into object space gives the same hits as transforming the mesh")
    print("""  Correction to lesson 5 §5.8: BLASes are NOT 'never rebuilt' — skinned and
  deforming meshes refit or rebuild their BLAS every frame; the TLAS over
  instances is usually REBUILT each frame (it is small), not refit.""")


def main():
    rng = np.random.default_rng(6)
    exp_6_1(rng)
    exp_6_2(rng)
    exp_6_3(rng)


if __name__ == "__main__":
    main()
