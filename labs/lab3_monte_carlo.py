"""Lab 3 — Monte Carlo path tracing, *verified* (companion to Lesson 3 / step 03).

A path tracer that "looks right" can still be wrong. Graphics researchers
check estimators against cases with a known answer. You will too.

Experiments
  3.1  Is `normal + random_unit_vector()` cosine-weighted? Test the claim
       statistically.
  3.2  Convergence rate: does the *variance* or the *standard deviation* fall
       as 1/sqrt(N)? Fit the slope.
  3.3  Furnace tests: (a) a sphere in a uniform white sky; (b) the inside of a
       glowing diffuse sphere, where L = E / (1 - albedo) exactly. Measure the
       bias of the course's MAX_BOUNCES = 16 cut-off and show that Russian
       roulette removes it.
  3.4  Gamma: what does an unencoded image *actually* look like on an sRGB
       monitor? Darker or "washed-out grey"?
  3.5  Render step 03's scene, and feed the real path lengths into Lab 1's
       SIMT model.

Run:  python lab3_monte_carlo.py          (~1 minute)
"""
import numpy as np

from rtlab import (LAMBERT, Scene, banner, camera_pinhole_fixed, camera_rays, check,
                   decode_srgb, dot, encode, path_trace, radiance, random_unit_vector,
                   save_image, scene_step3, sky_black, sky_uniform)
from lab1_gpu_model import warp_efficiency, wavefront_efficiency

# ----------------------------------------------------------------------------
# 3.1 cosine-weighted sampling
# ----------------------------------------------------------------------------

def exp_3_1(rng):
    banner("3.1  Is n + random_unit_vector() cosine-weighted?")
    n = np.array([0.0, 0.0, 1.0])
    k = 1_000_000
    d = n + random_unit_vector(rng, k)
    cos = d[:, 2] / np.linalg.norm(d, axis=1)
    # For pdf(w) = cos/pi, cos(theta) has density 2c on [0,1] -> cos^2 ~ U(0,1)
    u = np.sort(cos ** 2)
    ks = np.max(np.abs(u - np.arange(1, k + 1) / k))
    print(f"  E[cos theta] = {cos.mean():.4f}   (cosine pdf predicts 2/3 = 0.6667;"
          f" uniform hemisphere would give 0.5)")
    print(f"  Kolmogorov-Smirnov distance of cos^2 from U(0,1): {ks:.4f}"
          f"  (1% critical value {1.63 / np.sqrt(k):.4f})")
    z = (cos.mean() - 2 / 3) / (cos.std() / np.sqrt(k))
    check(abs(z) < 4 and ks < 1.63 / np.sqrt(k),
          "the distribution is EXACTLY cos/pi — not 'approximately' (lesson 3 §3.4,"
          " 03_progressive_paths.cu:194)")
    print("  Proof: p + n + u is uniform on a unit sphere that touches the surface at p.")
    print("  A ray from p at angle theta meets it at distance 2cos(theta), at incidence")
    print("  theta (isosceles triangle), so dA = (2cos)^2 dw / cos = 4 cos(theta) dw.")


# ----------------------------------------------------------------------------
# 3.2 convergence rate
# ----------------------------------------------------------------------------

def exp_3_2(rng):
    banner("3.2  Convergence: what falls like 1/sqrt(N)?")
    scene = scene_step3()
    cam = camera_pinhole_fixed(16 / 9)
    W, H = 160, 90
    # one pixel on the red hero sphere, near its shading terminator
    px, py = 82, 44
    o, d, pix = camera_rays(cam, W, H, rng, spp=1)
    k = py * W + px
    o1, d1 = o[k], d[k]
    total = 2 ** 15
    # jitter within the pixel to include anti-aliasing noise as in the course
    jx, jy = rng.random(total), rng.random(total)
    dirs = (cam.lower_left + ((px + jx) / W)[:, None] * cam.horizontal
            + (((H - 1 - py) + jy) / H)[:, None] * cam.vertical - cam.origin)
    L, _, _ = radiance(scene, np.broadcast_to(o1, (total, 3)).copy(), dirs, rng)
    lum = L @ np.array([0.2126, 0.7152, 0.0722])
    truth = lum.mean()
    Ns = 2 ** np.arange(0, 10)
    std = []
    for N in Ns:
        est = lum[: (total // N) * N].reshape(-1, N).mean(axis=1)
        std.append(est.std())
    std = np.array(std)
    slope_std = np.polyfit(np.log(Ns), np.log(std), 1)[0]
    slope_var = np.polyfit(np.log(Ns), np.log(std ** 2), 1)[0]
    for N, s in zip(Ns, std):
        print(f"  N = {N:4d} spp: std of the pixel estimate = {s:.4f}")
    print(f"  fitted slope: std ~ N^{slope_std:.2f}, variance ~ N^{slope_var:.2f}  "
          f"(pixel mean {truth:.3f})")
    check(abs(slope_std + 0.5) < 0.05, "standard deviation (the visible noise) ~ 1/sqrt(N)")
    check(abs(slope_var + 1.0) < 0.1,
          "variance ~ 1/N — lesson 3 §3.5 says 'variance drops as 1/sqrt(N)': wrong quantity")


# ----------------------------------------------------------------------------
# 3.3 furnace tests
# ----------------------------------------------------------------------------

def exp_3_3(rng):
    banner("3.3a  White furnace: a grey sphere (albedo 0.8) under a uniform sky of 1.0")
    s = Scene(np.array([[0.0, 0, -3]]), np.array([1.0]), np.array([LAMBERT]),
              np.array([[0.8, 0.8, 0.8]]))
    cam = camera_pinhole_fixed(1.0)
    img, _ = path_trace(s, cam, 64, 64, 64, rng, sky=sky_uniform(1.0))
    centre = img[24:40, 24:40].mean()
    corner = img[:4, :4].mean()
    print(f"  sphere pixels: {centre:.4f} (expect 0.8000)   sky pixels: {corner:.4f} (expect 1)")
    check(abs(centre - 0.8) < 0.01, "diffuse BRDF and sampling pdf are consistent (energy = albedo)")

    banner("3.3b  Inside a glowing grey room: L = E / (1 - rho) exactly")
    print("  Camera at the centre of a closed diffuse sphere, emission E = 1 everywhere.")
    print("  Every bounce adds rho^k E, so the exact pixel value is E / (1 - rho).")
    print("  rho  | exact  | MAX_BOUNCES=16 (course) | bias   | + Russian roulette | segments/path")
    n = 200_000
    results = {}
    for rho in (0.5, 0.8, 0.9, 0.95):
        room = Scene(np.array([[0.0, 0, 0]]), np.array([10.0]), np.array([LAMBERT]),
                     np.array([[rho] * 3]), emission=np.array([[1.0, 1.0, 1.0]]))
        o = np.zeros((n, 3))
        d = random_unit_vector(rng, n)
        L16, _, seg16 = radiance(room, o, d, rng, max_bounces=16, sky=sky_black)
        Lrr, _, segrr = radiance(room, o, d, rng, max_bounces=10_000, sky=sky_black,
                                 rr_start=3)
        exact = 1 / (1 - rho)
        m16, mrr = L16[:, 0].mean(), Lrr[:, 0].mean()
        se = Lrr[:, 0].std() / np.sqrt(n)
        results[rho] = (exact, m16, mrr, se)
        print(f"  {rho:4.2f} | {exact:6.2f} | {m16:23.3f} | {m16 / exact - 1:+6.1%} | "
              f"{mrr:9.3f} ± {2 * se:5.3f} | {seg16 / n:5.1f} vs {segrr / n:5.1f}")
    e, m16, _, _ = results[0.9]
    check(m16 / e - 1 < -0.15,
          "at albedo 0.9 the 16-bounce cut-off loses >15% of the light (lesson 3 §3.1 says"
          " 'the tail contributes almost nothing')")
    check(all(abs(mrr - ex) < 3 * se + 1e-9 for ex, _, mrr, se in results.values()),
          "Russian roulette is unbiased: every RR estimate is within 3 standard errors")
    print("""  Read-out: truncation bias is (rho^B). Dark scenes hide it; snow, white
  interiors and clouds do not. Russian roulette ends paths early *and* keeps
  the expectation exact — it is a correctness tool, not only a speed trick.""")


# ----------------------------------------------------------------------------
# 3.4 + 3.5 render, gamma, real path lengths
# ----------------------------------------------------------------------------

def exp_3_4_3_5(rng):
    banner("3.5  Path-trace step 03's scene (aspect fixed), 320x180, 64 spp")
    scene = scene_step3()
    W, H = 320, 180
    img, st = path_trace(scene, camera_pinhole_fixed(W / H), W, H, 64, rng)
    print(f"  {st.paths:,} paths, {st.rays:,} ray segments in {st.seconds:.1f} s "
          f"(NumPy on the CPU; your 2080 Ti will be ~1000x faster)")
    hist = st.bounce_hist / st.bounce_hist.sum()
    print("  path length distribution:", " ".join(f"{k}:{p:.0%}" for k, p in enumerate(hist) if p > 0.005))
    save_image("lab3_step3_srgb", img, "srgb")

    # real per-pixel path lengths -> SIMT efficiency, using the course's 16x16 blocks
    _, depth, _ = radiance(scene, *camera_rays(camera_pinhole_fixed(W / H), W, H, rng)[:2], rng)
    depth = depth.reshape(H, W)
    tiles = depth[: H // 2 * 2, : W // 16 * 16].reshape(H // 2, 2, W // 16, 16)
    lanes = tiles.transpose(0, 2, 1, 3).reshape(-1)      # warps = 16x2 pixel tiles
    print(f"  SIMT efficiency of the bounce loop with 16x2-pixel warps: "
          f"{warp_efficiency(lanes):.0%} (megakernel) vs {wavefront_efficiency(lanes):.0%} (wavefront)")

    banner("3.4  Gamma: what does the monitor actually emit?")
    w = np.array([0.2126, 0.7152, 0.0722])
    true_lum = (np.clip(img, 0, 1) @ w).mean()
    for name, tf in (("no encoding", None), ("sqrt (course)", "sqrt"), ("sRGB", "srgb")):
        shown = decode_srgb(encode(img, tf))          # the display applies the sRGB EOTF
        print(f"  {name:14s}: displayed mean luminance {(shown @ w).mean():.3f}   "
              f"(scene: {true_lum:.3f})")
        save_image(f"lab3_step3_{tf or 'none'}", img, tf)
    none_lum = (decode_srgb(encode(img, None)) @ w).mean()
    check(none_lum < 0.7 * true_lum,
          "forgetting gamma makes the picture much DARKER — not 'washed-out grey' (lesson 3 §3.7)")
    print("  (Washed-out grey is the symptom of encoding TWICE. Linear 0.5 sent")
    print(f"   unencoded is shown at {decode_srgb(128):.3f} of full brightness.)")


def main():
    rng = np.random.default_rng(3)
    exp_3_1(rng)
    exp_3_2(rng)
    exp_3_3(rng)
    exp_3_4_3_5(rng)


if __name__ == "__main__":
    main()
