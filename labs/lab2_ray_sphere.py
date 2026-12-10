"""Lab 2 — Rays, spheres and floating point (companion to Lesson 2 / step 02).

Experiments
  2.1  Render steps/02 (normal shading) and MEASURE the hero sphere on screen.
       Is it round?
  2.2  float32 and the quadratic: catastrophic cancellation in the "half-b"
       near root for small, distant spheres, and the stable fix
       (Haines et al., Ray Tracing Gems I, ch. 7).
  2.3  Self-intersection ("shadow acne") on the r = 1000 ground sphere of
       step 04: how often does a bounced float32 ray re-hit its own surface
       for t_min = 0, 1e-4, 1e-3?

Run:  python lab2_ray_sphere.py
"""
import numpy as np

from rtlab import (banner, camera_course_pinhole, camera_pinhole_fixed, camera_rays,
                   check, dot, intersect_brute, normalize, save_image, scene_step3,
                   sky_course)

# ----------------------------------------------------------------------------
# 2.1 normal shading + aspect-ratio measurement
# ----------------------------------------------------------------------------

def render_normals(scene, cam, W, H):
    o, d, _ = camera_rays(cam, W, H)
    t, s = intersect_brute(scene, o, d)
    img = sky_course(d)
    hit = s >= 0
    p = o[hit] + t[hit][:, None] * d[hit]
    n = (p - scene.center[s[hit]]) / scene.radius[s[hit]][:, None]
    n = np.where((dot(d[hit], n) < 0)[:, None], n, -n)
    img[hit] = 0.5 * (n + 1.0)
    return img.reshape(H, W, 3), s.reshape(H, W)


def bbox_aspect(mask):
    ys, xs = np.nonzero(mask)
    return (xs.max() - xs.min() + 1) / (ys.max() - ys.min() + 1)


def exp_2_1():
    banner("2.1  Is the hero sphere round on screen?")
    W, H = 800, 450
    scene = scene_step3()
    img, ids = render_normals(scene, camera_course_pinhole(), W, H)
    a_course = bbox_aspect(ids == 0)
    img_f, ids_f = render_normals(scene, camera_pinhole_fixed(W / H), W, H)
    a_fixed = bbox_aspect(ids_f == 0)
    print(f"  hero width/height on screen, course camera (4x2 viewport): {a_course:.3f}")
    print(f"  hero width/height on screen, viewport 2*(16/9) x 2       : {a_fixed:.3f}")
    check(abs(a_course - (2 / (16 / 9)) ** -1) < 0.02,
          "course camera squashes spheres horizontally by 16/9 / 2 = 0.889")
    check(abs(a_fixed - 1.0) < 0.02, "matching the viewport to the image aspect makes it round")
    print("  The first edition's 4x2 viewport is a 2:1 frustum on a 16:9 image (steps 02,")
    print("  03, rtcore_hello.cu; fixed in this edition). Step 04 always used `aspect`.")
    save_image("lab2_normals_course_camera", img, transfer=None)
    save_image("lab2_normals_fixed_camera", img_f, transfer=None)


# ----------------------------------------------------------------------------
# 2.2 precision of the quadratic in float32
# ----------------------------------------------------------------------------
f32 = np.float32


def near_root_halfb(o, d, c, r):
    """Exactly the course's arithmetic, in float32."""
    oc = (o - c).astype(f32)
    a = np.sum(d * d, axis=1, dtype=f32)
    hb = np.sum(oc * d, axis=1, dtype=f32)
    cc = np.sum(oc * oc, axis=1, dtype=f32) - f32(r) * f32(r)
    disc = hb * hb - a * cc
    return (-hb - np.sqrt(np.maximum(disc, f32(0)))) / a, disc


def near_root_stable(o, d, c, r):
    """RTG I ch. 7: compute the discriminant from the perpendicular distance
    (no cancellation in b^2 - ac) and form the roots without subtracting
    nearly equal numbers: q = -(hb + sign(hb) sqrt(disc)), t = c/q or q/a."""
    oc = (o - c).astype(f32)
    a = np.sum(d * d, axis=1, dtype=f32)
    hb = np.sum(oc * d, axis=1, dtype=f32)
    cc = np.sum(oc * oc, axis=1, dtype=f32) - f32(r) * f32(r)
    perp = oc - (hb / a)[:, None] * d                 # oc minus its projection on d
    disc = a * (f32(r) * f32(r) - np.sum(perp * perp, axis=1, dtype=f32))
    q = -(hb + np.copysign(np.sqrt(np.maximum(disc, f32(0))), hb))
    t1, t2 = cc / q, q / a
    return np.minimum(t1, t2), disc


def near_root_f64(o, d, c, r):
    o, d, c = (np.asarray(x, np.float64) for x in (o, d, c))
    oc = o - c
    a = np.sum(d * d, axis=1)
    hb = np.sum(oc * d, axis=1)
    cc = np.sum(oc * oc, axis=1) - r * r
    disc = hb * hb - a * cc
    return (-hb - np.sqrt(np.maximum(disc, 0))) / a, disc


def exp_2_2(rng):
    banner("2.2  float32 cancellation: a 0.2-radius sphere at growing distance")
    print("  distance | half-b: median ||p-c|-r| | stable: median ||p-c|-r|")
    rows = []
    for dist in (10, 100, 1_000, 10_000):
        n = 20_000
        c = np.array([0.0, 0.0, -dist])
        r = 0.2
        # aim at random points of the sphere's disk (all rays truly hit)
        tgt = c + np.c_[rng.uniform(-1, 1, (n, 2)) * r * 0.7, np.zeros(n)]
        o = np.zeros((n, 3), f32)
        d = normalize(tgt - o).astype(f32)
        t_ref, _ = near_root_f64(o, d, c, r)
        res = {}
        for name, fn in (("halfb", near_root_halfb), ("stable", near_root_stable)):
            t, disc = fn(o, d, c, r)
            p = o.astype(np.float64) + t.astype(np.float64)[:, None] * d.astype(np.float64)
            surf_err = np.abs(np.linalg.norm(p - c, axis=1) - r)
            res[name] = (np.nanmedian(surf_err), np.mean(disc < 0))
        rows.append((dist, res))
        print(f"  {dist:8d} | {res['halfb'][0]:23.2e} | {res['stable'][0]:23.2e}")
    worst = rows[-1][1]
    check(worst["halfb"][0] > 100 * worst["stable"][0],
          "at 10,000 units the course's formula is >100x less accurate than the stable one")
    check(worst["halfb"][0] > 0.2 * 0.2,
          "at 10,000 units the course's hit points are off by >20% of the radius")
    print("""  Why: b^2 and ac are both ~dist^2 and nearly equal, so b^2 - ac loses
  ~log2(dist^2/r^2) bits (at 10,000 units it rounds to exactly 0, i.e. every
  ray "grazes" the sphere and t lands near its centre plane); then
  -b - sqrt(disc) subtracts two numbers of size ~dist.
  Game worlds are kilometres wide — this is a real bug class (z-fighting,
  sparkling silhouettes), and the reason engines rebase coordinates near the
  camera.""")


# ----------------------------------------------------------------------------
# 2.3 self-intersection on the giant ground sphere
# ----------------------------------------------------------------------------

def exp_2_3(rng):
    banner("2.3  Self-intersection on the r = 1000 ground sphere (float32)")
    n = 200_000
    C = np.array([0.0, -1000.0, 0.0], f32)
    R = f32(1000.0)
    # hit points: camera of step 04 looking at the ground near the heroes
    cam = np.array([13, 2, 3], f32)
    tgt = np.c_[rng.uniform(-10, 10, n), np.zeros(n), rng.uniform(-10, 10, n)].astype(f32)
    d0 = (tgt - cam).astype(f32)
    t0, _ = near_root_halfb(np.broadcast_to(cam, (n, 3)), d0, C, R)
    p = (cam + t0[:, None] * d0).astype(f32)              # float32 hit point
    nrm = ((p - C) / R).astype(f32)
    # diffuse bounce away from the surface
    u = rng.standard_normal((n, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    d1 = (nrm + u).astype(f32)
    # re-intersect the SAME sphere from p (both roots, float32)
    oc = (p - C).astype(f32)
    a = np.sum(d1 * d1, axis=1, dtype=f32)
    hb = np.sum(oc * d1, axis=1, dtype=f32)
    cc = np.sum(oc * oc, axis=1, dtype=f32) - R * R
    disc = hb * hb - a * cc
    sq = np.sqrt(np.maximum(disc, f32(0)))
    r1, r2 = (-hb - sq) / a, (-hb + sq) / a
    print(f"  |p - C| - R of float32 hit points: median {np.median(np.abs(np.linalg.norm(p.astype(np.float64) - C, axis=1) - 1000)):.2e}, "
          f"max {np.max(np.abs(np.linalg.norm(p.astype(np.float64) - C, axis=1) - 1000)):.2e}")
    print("  t_min   | fraction of bounce rays that re-hit their own ground point")
    fr = {}
    for tmin in (0.0, 1e-4, 1e-3, 1e-2):
        self_hit = ((disc >= 0) & (((r1 > tmin) & (r1 < 1e-2)) | ((r2 > tmin) & (r2 < 1e-2))))
        fr[tmin] = self_hit.mean()
        print(f"  {tmin:7.0e} | {fr[tmin]:.2%}")
    check(fr[0.0] > 0.05, "t_min = 0 makes many bounce rays hit their own surface (acne)")
    check(fr[1e-3] < fr[0.0] / 5, "the course's t_min = 0.001 suppresses most, not necessarily all")
    print("""  Note the scale: float32 hit points on the ground sit up to ~1e-5 off the
  surface, because |oc|^2 ~ 1e6 has an ulp of 0.0625 in float32. A fixed epsilon is
  scene-scale dependent; production renderers offset the ORIGIN along the
  normal by an amount proportional to |p| (Wächter & Binder, Ray Tracing
  Gems I, ch. 6), and use a plane, not a 1000-unit sphere, for the ground.""")


def main():
    rng = np.random.default_rng(2)
    exp_2_1()
    exp_2_2(rng)
    exp_2_3(rng)


if __name__ == "__main__":
    main()
