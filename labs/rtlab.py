"""rtlab — the shared toolkit for the Python labs.

Everything here is NumPy, vectorised over *rays* — a "wavefront" path tracer.
That is deliberate: a NumPy expression over an array of N rays is the same
shape of computation as a CUDA kernel over N threads (one lane per ray), and
the structure of `path_trace()` below (intersect all rays -> shade all hits ->
compact survivors -> repeat) is exactly the *wavefront* GPU architecture of
Laine, Karras & Aila, "Megakernels Considered Harmful" (HPG 2013).

The scene, camera and material conventions mirror steps/0x_*.cu so that
numbers measured here transfer to the CUDA code.
"""
from __future__ import annotations

import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

try:  # Windows consoles default to cp1252; the labs print unicode
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

OUT = Path(__file__).resolve().parent / "out"

# --------------------------------------------------------------------------
# vector helpers on (..., 3) arrays
# --------------------------------------------------------------------------

def dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def length(a):
    return np.sqrt(dot(a, a))


def normalize(a):
    return a / length(a)[..., None]


def reflect(v, n):
    return v - 2.0 * dot(v, n)[..., None] * n


def refract(uv, n, eta_ratio):
    """Course's refract() (RTIOW form), vectorised. uv must be unit length."""
    cos_t = np.minimum(dot(-uv, n), 1.0)
    r_perp = (uv + n * cos_t[..., None]) * eta_ratio[..., None]
    r_par = -np.sqrt(np.abs(1.0 - dot(r_perp, r_perp)))[..., None] * n
    return r_perp + r_par


def schlick(cosine, ratio):
    r0 = ((1.0 - ratio) / (1.0 + ratio)) ** 2
    return r0 + (1.0 - r0) * (1.0 - cosine) ** 5


def random_unit_vector(rng, n):
    """Uniform on the unit sphere (Gaussian trick: same distribution as the
    course's rejection sampler, but branch-free — no warp divergence)."""
    v = rng.standard_normal((n, 3))
    return normalize(v)


def random_in_unit_sphere(rng, n):
    return random_unit_vector(rng, n) * np.cbrt(rng.random(n))[:, None]


def random_in_unit_disk(rng, n):
    r = np.sqrt(rng.random(n))
    phi = 2 * np.pi * rng.random(n)
    return np.stack([r * np.cos(phi), r * np.sin(phi), np.zeros(n)], axis=1)


# --------------------------------------------------------------------------
# images
# --------------------------------------------------------------------------

def encode(img, transfer="srgb"):
    """Linear radiance -> 8-bit display values.

    transfer: "srgb" (the real standard), "sqrt" (the course's gamma-2
    shortcut) or None (no encoding — what you get if you forget)."""
    x = np.clip(img, 0.0, 1.0)
    if transfer == "srgb":
        x = np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)
    elif transfer == "sqrt":
        x = np.sqrt(x)
    elif transfer is not None:
        raise ValueError(transfer)
    return (x * 255.0 + 0.5).astype(np.uint8)


def decode_srgb(v8):
    """8-bit sRGB -> linear light (what the monitor actually emits)."""
    x = np.asarray(v8, dtype=np.float64) / 255.0
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def save_image(name, img, transfer="srgb"):
    """Save an HxWx3 linear image to labs/out/<name>.png (or .ppm w/o Pillow)."""
    OUT.mkdir(exist_ok=True)
    data = encode(img, transfer) if img.dtype != np.uint8 else img
    try:
        from PIL import Image

        path = OUT / f"{name}.png"
        Image.fromarray(data).save(path)
    except ImportError:
        path = OUT / f"{name}.ppm"
        h, w, _ = data.shape
        with open(path, "wb") as f:
            f.write(f"P6\n{w} {h}\n255\n".encode())
            f.write(data.tobytes())
    print(f"  -> wrote {path.relative_to(OUT.parent.parent)}")
    return path


# --------------------------------------------------------------------------
# scenes (mirror the course's .cu files)
# --------------------------------------------------------------------------
LAMBERT, METAL, DIELECTRIC, EMISSIVE = 0, 1, 2, 3


@dataclass
class Scene:
    center: np.ndarray            # (M, 3)
    radius: np.ndarray            # (M,)
    mat: np.ndarray               # (M,) int  material type
    albedo: np.ndarray            # (M, 3)    (emission colour for EMISSIVE)
    fuzz: np.ndarray = None       # (M,)
    ior: np.ndarray = None        # (M,)
    name: str = "scene"
    emission: np.ndarray = None   # (M, 3) emitted radiance of non-EMISSIVE surfaces

    def __post_init__(self):
        m = len(self.radius)
        if self.fuzz is None:
            self.fuzz = np.zeros(m)
        if self.ior is None:
            self.ior = np.ones(m)
        if self.emission is None:
            self.emission = np.zeros((m, 3))

    def __len__(self):
        return len(self.radius)

    def subset(self, idx):
        idx = np.asarray(idx)
        return Scene(self.center[idx], self.radius[idx], self.mat[idx],
                     self.albedo[idx], self.fuzz[idx], self.ior[idx], self.name,
                     self.emission[idx])


def scene_step3():
    """The 4-sphere scene of steps/02 and steps/03 (diffuse albedos of 03)."""
    c = np.array([[0, 0, -1], [0, -100.5, -1], [-1.15, 0, -1.4], [1.15, 0, -1.4]], float)
    r = np.array([0.5, 100.0, 0.5, 0.5])
    alb = np.array([[0.7, 0.3, 0.3], [0.8, 0.8, 0.0], [0.3, 0.6, 0.3], [0.3, 0.4, 0.8]])
    return Scene(c, r, np.full(4, LAMBERT), alb, name="step3")


class LCG:
    """Bit-exact replica of frand() in steps/04_full_scene.cu and 05_bvh.cu."""

    def __init__(self, seed=42):
        self.s = seed

    def __call__(self):
        self.s = (self.s * 1664525 + 1013904223) & 0xFFFFFFFF
        return (self.s & 0x00FFFFFF) * (1.0 / 16777216.0)


def scene_rtiow(seed=42):
    """The ~490-sphere scene of steps/04 and 05, built with the same LCG.

    NOTE: the C++ writes `Point3 center(a + 0.9f*frand(), 0.2f, b + 0.9f*frand())`
    and `Color3 albedo(frand()*frand(), ...)`. C++ does NOT specify the
    evaluation order of constructor arguments, so the "byte-identical scene on
    every machine" comment in the .cu is not guaranteed (MSVC and GCC may
    differ). We evaluate left-to-right, which is what brace-init `{...}` would
    guarantee in C++.
    """
    rnd = LCG(seed)
    C, R, M, A, F, I = [], [], [], [], [], []

    def add(c, r, m, a, f=0.0, i=1.0):
        C.append(c); R.append(r); M.append(m); A.append(a); F.append(f); I.append(i)

    add((0, -1000, 0), 1000.0, LAMBERT, (0.5, 0.5, 0.5))
    add((0, 1, 0), 1.0, DIELECTRIC, (1, 1, 1), 0.0, 1.5)
    add((-4, 1, 0), 1.0, LAMBERT, (0.4, 0.2, 0.1))
    add((4, 1, 0), 1.0, METAL, (0.7, 0.6, 0.5), 0.0)
    heroes = np.array([[0, 1, 0], [-4, 1, 0], [4, 1, 0]], float)
    for a in range(-11, 11):
        for b in range(-11, 11):
            center = np.array([a + 0.9 * rnd(), 0.2, b + 0.9 * rnd()])
            if np.any(np.linalg.norm(heroes - center, axis=1) < 1.3):
                continue
            choose = rnd()
            if choose < 0.8:
                add(center, 0.2, LAMBERT, (rnd() * rnd(), rnd() * rnd(), rnd() * rnd()))
            elif choose < 0.95:
                alb = (0.5 + 0.5 * rnd(), 0.5 + 0.5 * rnd(), 0.5 + 0.5 * rnd())
                add(center, 0.2, METAL, alb, rnd() * 0.5)
            else:
                add(center, 0.2, DIELECTRIC, (1, 1, 1), 0.0, 1.5)
    return Scene(np.array(C, float), np.array(R, float), np.array(M), np.array(A, float),
                 np.array(F, float), np.array(I, float), name="rtiow")


# --------------------------------------------------------------------------
# cameras
# --------------------------------------------------------------------------

@dataclass
class Camera:
    origin: np.ndarray
    lower_left: np.ndarray
    horizontal: np.ndarray
    vertical: np.ndarray
    u: np.ndarray = field(default_factory=lambda: np.array([1.0, 0, 0]))
    v: np.ndarray = field(default_factory=lambda: np.array([0, 1.0, 0]))
    lens_radius: float = 0.0


def camera_course_pinhole():
    """steps/02 and 03: a 4x2 viewport — a 2:1 frustum, even for a 16:9 image."""
    return Camera(np.zeros(3), np.array([-2.0, -1, -1]), np.array([4.0, 0, 0]),
                  np.array([0, 2.0, 0]))


def camera_pinhole_fixed(aspect):
    """Same camera with the viewport width matched to the image aspect."""
    w = 2.0 * aspect
    return Camera(np.zeros(3), np.array([-w / 2, -1, -1]), np.array([w, 0, 0]),
                  np.array([0, 2.0, 0]))


def camera_lookat(lookfrom, lookat, vup, vfov_deg, aspect, aperture, focus_dist):
    """make_camera() of steps/04 — look-at basis, vertical FOV, thin lens."""
    lookfrom, lookat, vup = (np.asarray(x, float) for x in (lookfrom, lookat, vup))
    h = 2.0 * np.tan(np.radians(vfov_deg) / 2)
    w = normalize(lookfrom - lookat)
    u = normalize(np.cross(vup, w))
    v = np.cross(w, u)
    horiz = u * aspect * h * focus_dist
    vert = v * h * focus_dist
    ll = lookfrom - horiz / 2 - vert / 2 - w * focus_dist
    return Camera(lookfrom, ll, horiz, vert, u, v, aperture / 2)


def camera_rays(cam, W, H, rng=None, spp=1, course_mapping=False):
    """Generate W*H*spp rays (pixel-major).  Returns (orig, dir, pixel_index).

    Pixel (ix, iy) with iy = 0 at the TOP row. Sample positions are
    s = (ix + jitter) / W, which covers [0, 1) exactly. course_mapping=True
    reproduces the .cu files' (ix + jitter) / (W - 1), which overshoots the
    viewport by one pixel on the right/top edge.
    """
    iy, ix = np.mgrid[0:H, 0:W]
    ix = np.repeat(ix.ravel(), spp).astype(float)
    iy = np.repeat(iy.ravel(), spp).astype(float)
    pix = np.repeat(np.arange(W * H), spp)
    n = ix.size
    jx = rng.random(n) if rng is not None else np.full(n, 0.5)
    jy = rng.random(n) if rng is not None else np.full(n, 0.5)
    dw, dh = (W - 1, H - 1) if course_mapping else (W, H)
    s = (ix + jx) / dw
    t = ((H - 1 - iy) + jy) / dh
    if cam.lens_radius > 0 and rng is not None:
        rd = random_in_unit_disk(rng, n) * cam.lens_radius
        off = rd[:, :1] * cam.u + rd[:, 1:2] * cam.v
    else:
        off = np.zeros((n, 3))
    orig = cam.origin + off
    d = cam.lower_left + s[:, None] * cam.horizontal + t[:, None] * cam.vertical - orig
    return orig, d, pix


# --------------------------------------------------------------------------
# intersection
# --------------------------------------------------------------------------

def hit_sphere_roots(o, d, c, r):
    """Course's half-b quadratic. Returns (disc, near, far) for every ray."""
    oc = o - c
    a = dot(d, d)
    hb = dot(oc, d)
    cc = dot(oc, oc) - r * r
    disc = hb * hb - a * cc
    sq = np.sqrt(np.maximum(disc, 0))
    return disc, (-hb - sq) / a, (-hb + sq) / a


def intersect_brute(scene, o, d, tmin=1e-3, tmax=np.inf):
    """hit_scene() of the course: every ray vs every sphere, t_max tightens.

    Returns (t, sphere_index) with index -1 for misses."""
    n = len(o)
    best_t = np.full(n, tmax, dtype=float)
    best_i = np.full(n, -1)
    for i in range(len(scene)):
        disc, r1, r2 = hit_sphere_roots(o, d, scene.center[i], scene.radius[i])
        root = np.where((r1 >= tmin) & (r1 <= best_t), r1, r2)
        ok = (disc >= 0) & (root >= tmin) & (root <= best_t)
        best_t = np.where(ok, root, best_t)
        best_i = np.where(ok, i, best_i)
    return best_t, best_i


# --------------------------------------------------------------------------
# skies (environment lights)
# --------------------------------------------------------------------------

def sky_course(d):
    t = 0.5 * (normalize(d)[:, 1] + 1.0)
    return (1 - t)[:, None] * np.array([1.0, 1, 1]) + t[:, None] * np.array([0.5, 0.7, 1.0])


def sky_uniform(value=1.0):
    return lambda d: np.full((len(d), 3), value, dtype=float)


def sky_black(d):
    return np.zeros((len(d), 3))


# --------------------------------------------------------------------------
# scattering (scatter() of steps/04, vectorised) + the wavefront path tracer
# --------------------------------------------------------------------------

def scatter(scene, d, p, s, rng):
    """Returns (new_dir, attenuation, alive, emitted) for hits on spheres s."""
    n_rays = len(s)
    out_n = (p - scene.center[s]) / scene.radius[s][:, None]
    front = dot(d, out_n) < 0
    nrm = np.where(front[:, None], out_n, -out_n)
    mt = scene.mat[s]
    new_d = np.empty_like(d)
    atten = scene.albedo[s].copy()
    alive = np.ones(n_rays, bool)
    emitted = scene.emission[s].copy()

    m = mt == LAMBERT
    if m.any():
        nd = nrm[m] + random_unit_vector(rng, m.sum())
        degenerate = dot(nd, nd) < 1e-8
        nd[degenerate] = nrm[m][degenerate]
        new_d[m] = nd
    m = mt == METAL
    if m.any():
        refl = reflect(normalize(d[m]), nrm[m])
        nd = refl + scene.fuzz[s][m][:, None] * random_in_unit_sphere(rng, m.sum())
        new_d[m] = nd
        alive[m] = dot(nd, nrm[m]) > 0
    m = mt == DIELECTRIC
    if m.any():
        ior = scene.ior[s][m]
        ratio = np.where(front[m], 1.0 / ior, ior)
        ud = normalize(d[m])
        nm = nrm[m]
        cos_t = np.minimum(dot(-ud, nm), 1.0)
        sin_t = np.sqrt(np.maximum(0.0, 1.0 - cos_t ** 2))
        tir = ratio * sin_t > 1.0
        refl = tir | (schlick(cos_t, ratio) > rng.random(m.sum()))
        nd = np.where(refl[:, None], reflect(ud, nm), refract(ud, nm, ratio))
        new_d[m] = nd
        atten[m] = 1.0
    m = mt == EMISSIVE
    if m.any():
        emitted[m] = scene.albedo[s][m]
        alive[m] = False
    return new_d, atten, alive, emitted


@dataclass
class TraceStats:
    rays: int = 0           # total ray segments traced (all bounces)
    paths: int = 0          # camera samples
    seconds: float = 0.0
    bounce_hist: np.ndarray = None


def radiance(scene, o, d, rng, max_bounces=16, sky=sky_course, rr_start=None,
             intersect=intersect_brute):
    """Trace one path per ray (o, d). Returns (L (n,3), depth (n,), segments).

    This is the body of render_sample() in steps/03-05: radiance accumulates,
    throughput attenuates, the ray moves — but run as a wavefront: each
    bounce intersects ALL live rays, then the survivors are compacted.
    rr_start: bounce index from which Russian roulette is applied
              (None = the course's hard MAX_BOUNCES cut-off only).
    """
    n = len(o)
    thr = np.ones((n, 3))
    rad = np.zeros((n, 3))
    alive_idx = np.arange(n)
    depth = np.zeros(n, int)
    segments = 0
    for b in range(max_bounces):
        if len(alive_idx) == 0:
            break
        segments += len(alive_idx)
        t, s = intersect(scene, o, d)
        miss = s < 0
        rad[alive_idx[miss]] += thr[miss] * sky(d[miss])
        hit = ~miss
        p = o[hit] + t[hit][:, None] * d[hit]
        nd, att, alive, emit = scatter(scene, d[hit], p, s[hit], rng)
        idx = alive_idx[hit]
        rad[idx] += thr[hit] * emit
        thr_h = thr[hit] * att
        depth[idx] = b + 1
        if rr_start is not None and b + 1 >= rr_start:
            q = np.clip(thr_h.max(axis=1), 0.05, 1.0)   # survival probability
            alive &= rng.random(len(q)) < q
            thr_h = thr_h / q[:, None]                  # keeps the estimator unbiased
        alive_idx = idx[alive]
        o, d, thr = p[alive], nd[alive], thr_h[alive]
    return rad, depth, segments


def path_trace(scene, cam, W, H, spp, rng, max_bounces=16, sky=sky_course,
               rr_start=None, intersect=intersect_brute, chunk=1 << 17,
               course_mapping=False):
    """Render W x H at spp samples/pixel. Returns (image HxWx3 linear, TraceStats)."""
    t0 = time.perf_counter()
    st = TraceStats(bounce_hist=np.zeros(max_bounces + 1, int))
    o_all, d_all, pix_all = camera_rays(cam, W, H, rng, spp, course_mapping)
    accum = np.zeros((W * H, 3))
    for c0 in range(0, len(o_all), chunk):
        sl = slice(c0, c0 + chunk)
        rad, depth, seg = radiance(scene, o_all[sl], d_all[sl], rng, max_bounces,
                                   sky, rr_start, intersect)
        np.add.at(accum, pix_all[sl], rad)
        st.rays += seg
        st.bounce_hist += np.bincount(depth, minlength=max_bounces + 1)[:max_bounces + 1]
    st.paths = len(o_all)
    st.seconds = time.perf_counter() - t0
    return (accum / spp).reshape(H, W, 3), st


def banner(title):
    line = "=" * 78
    print(f"\n{line}\n{title}\n{line}")


RESULTS = []


def check(cond, msg):
    """Lab assertion: prints PASS/FAIL, records it, returns cond (doesn't abort)."""
    print(f"  [{'PASS' if cond else 'FAIL'}] {msg}")
    RESULTS.append((bool(cond), msg))
    return bool(cond)
