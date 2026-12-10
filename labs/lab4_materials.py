"""Lab 4 — Materials and optics, checked against physics (Lesson 4 / step 04).

Experiments
  4.1  Snell's law and total internal reflection: in which direction does
       TIR happen? (Compare with lesson 4 §4.2's wording.)
  4.2  Property-test the course's refract(): Snell's law, unit length,
       coplanarity — on 100,000 random configurations.
  4.3  Schlick vs exact Fresnel, entering and leaving glass. When is the
       course's schlick(cos_incident) wrong?
  4.4  Energy conservation: clear glass and a perfect mirror in a white
       furnace must *disappear*.
  4.5  Render the course's capstone scene (bit-exact LCG replica) and check
       the lesson's description of it.

Run:  python lab4_materials.py          (~1 minute)
"""
import numpy as np

from rtlab import (DIELECTRIC, METAL, Scene, banner, camera_lookat, camera_pinhole_fixed,
                   camera_rays, check, intersect_brute, dot, normalize, path_trace, reflect, refract, save_image,
                   schlick, scene_rtiow, sky_uniform)

IOR = 1.5


def fresnel_exact(cos_i, n1, n2):
    """Unpolarised Fresnel reflectance of a smooth dielectric interface."""
    sin_t = n1 / n2 * np.sqrt(np.maximum(0, 1 - cos_i ** 2))
    tir = sin_t >= 1
    cos_t = np.sqrt(np.maximum(0, 1 - sin_t ** 2))
    rs = ((n1 * cos_i - n2 * cos_t) / (n1 * cos_i + n2 * cos_t)) ** 2
    rp = ((n1 * cos_t - n2 * cos_i) / (n1 * cos_t + n2 * cos_i)) ** 2
    return np.where(tir, 1.0, 0.5 * (rs + rp))


def exp_4_1():
    banner("4.1  Where does total internal reflection happen?")
    theta = np.radians(np.arange(0, 90, 0.1))
    sin_i = np.sin(theta)
    tir_enter = (1 / IOR) * sin_i > 1          # air -> glass (front_face: ratio 1/ior)
    tir_leave = IOR * sin_i > 1                # glass -> air (back face: ratio ior)
    crit = np.degrees(theta[np.argmax(tir_leave)])
    print(f"  air -> glass: TIR at {tir_enter.sum()} of {len(theta)} angles")
    print(f"  glass -> air: TIR from {crit:.1f} deg (asin(1/1.5) = {np.degrees(np.arcsin(1 / IOR)):.1f} deg)")
    check(not tir_enter.any(), "entering the denser medium NEVER totally reflects")
    check(abs(crit - 41.8) < 0.15, "leaving glass totally reflects beyond the critical angle")
    print("  Lesson 4 §4.2 says TIR happens 'when entering a denser medium' — backwards.")
    print("  The CODE (ratio * sin_t > 1 with ratio = ior on back faces) is correct.")


def exp_4_2(rng):
    banner("4.2  Property test of refract() — 100,000 random cases")
    n_cases = 100_000
    nrm = normalize(rng.standard_normal((n_cases, 3)))
    d = normalize(rng.standard_normal((n_cases, 3)))
    d = np.where((dot(d, nrm) > 0)[:, None], -d, d)          # incoming against n
    ratio = np.where(rng.random(n_cases) < 0.5, 1 / IOR, IOR)
    cos_i = -dot(d, nrm)
    ok = ratio * np.sqrt(1 - cos_i ** 2) <= 1                # exclude TIR cases
    t = refract(d[ok], nrm[ok], ratio[ok])
    sin_i = np.sqrt(1 - cos_i[ok] ** 2)
    sin_t = np.linalg.norm(np.cross(t, nrm[ok]), axis=1) / np.linalg.norm(t, axis=1)
    coplanar = np.abs(dot(np.cross(d[ok], nrm[ok]), t))
    e_snell = np.max(np.abs(sin_t - ratio[ok] * sin_i))
    e_unit = np.max(np.abs(np.linalg.norm(t, axis=1) - 1))
    print(f"  max |sin_t - ratio*sin_i| = {e_snell:.1e},  max ||t|-1| = {e_unit:.1e},"
          f"  max coplanarity error = {coplanar.max():.1e}")
    check(e_snell < 1e-9 and e_unit < 1e-9 and coplanar.max() < 1e-9,
          "refract() obeys Snell's law, returns unit vectors, stays in the plane of incidence")
    check(np.all(dot(t, nrm[ok]) < 0), "the refracted ray continues to the far side of the surface")


def exp_4_3():
    banner("4.3  Schlick's approximation vs exact Fresnel (glass, n = 1.5)")
    print("  angle | entering: exact  Schlick | leaving: exact  Schlick(cos_i)  Schlick(cos_t)")
    worst_leave_i = worst_leave_t = 0.0
    for deg in (0, 20, 30, 35, 40, 41, 45, 60, 80):
        c = np.cos(np.radians(deg))
        fe = fresnel_exact(c, 1.0, IOR)
        se = schlick(c, 1 / IOR)
        fl = fresnel_exact(c, IOR, 1.0)
        sl_i = schlick(c, IOR)                                       # what the course does
        sin_t = IOR * np.sin(np.radians(deg))
        sl_t = 1.0 if sin_t >= 1 else schlick(np.sqrt(1 - sin_t ** 2), IOR)
        if sin_t < 1:
            worst_leave_i = max(worst_leave_i, abs(sl_i - fl))
            worst_leave_t = max(worst_leave_t, abs(sl_t - fl))
        print(f"  {deg:5d} | {fe:13.3f} {se:8.3f} | {fl:12.3f} {sl_i:15.3f} {sl_t:15.3f}")
    print(f"  worst error when leaving glass: cos_i form {worst_leave_i:.2f}, cos_t form {worst_leave_t:.2f}")
    check(worst_leave_i > 3 * worst_leave_t,
          "inside the glass, Schlick must use the cosine on the LESS dense side (cos_t)")
    print("  RTIOW (and the course) feed cos_i on both sides: reflection is underestimated")
    print("  near the critical angle, which slightly dims the bright rim inside glass.")


def exp_4_4(rng):
    banner("4.4  Energy conservation in a white furnace")
    cam = camera_pinhole_fixed(1.0)
    W = H = 48
    o, d, _ = camera_rays(cam, W, H)
    probe = Scene(np.array([[0.0, 0, -3]]), np.array([1.0]), np.array([METAL]), np.ones((1, 3)))
    on_sphere = (intersect_brute(probe, o, d)[1] >= 0).reshape(H, W)
    results = {}
    for name, mat, extra in (("clear glass", DIELECTRIC, dict(ior=np.array([IOR]))),
                             ("perfect mirror", METAL, dict(fuzz=np.array([0.0]))),
                             ("rough metal f=0.5", METAL, dict(fuzz=np.array([0.5]))),
                             ("rough metal f=1.0", METAL, dict(fuzz=np.array([1.0])))):
        s = Scene(np.array([[0.0, 0, -3]]), np.array([1.0]), np.array([mat]),
                  np.array([[1.0, 1, 1]]), **extra)
        img, _ = path_trace(s, cam, W, H, 64, rng, sky=sky_uniform(1.0), max_bounces=32)
        v = img[on_sphere].mean()
        results[name] = v
        print(f"  {name:18s}: mean over the sphere = {v:.4f}  (energy-conserving -> 1.0000)")
    check(abs(results["clear glass"] - 1) < 5e-3, "clear glass conserves energy (it vanishes)")
    check(abs(results["perfect mirror"] - 1) < 1e-6, "a fuzz-0 mirror with albedo 1 vanishes")
    check(results["rough metal f=1.0"] < 0.95,
          "fuzzy metal LOSES energy: rays scattered below the surface are 'absorbed'")
    print("  The `return dot(scattered, n) > 0` in the metal case kills those rays, so a")
    print("  white fuzz-1 metal reflects only ~90% — darkest at grazing angles. Physically")
    print("  based microfacet models (GGX + energy compensation) fix this.")


def exp_4_5(rng):
    banner("4.5  The capstone scene, bit-exact replica of steps/04 (brute force)")
    scene = scene_rtiow()
    n = len(scene)
    print(f"  {n} spheres (1 ground + 3 heroes + {n - 4} small)")
    check(np.allclose(scene.center[1], [0, 1, 0]),
          "glass hero is at (0,1,0), resting on the ground — not 'at origin' (lesson 4 §4.4)")
    W, H, spp = 200, 112, 16
    cam = camera_lookat((13, 2, 3), (0, 0, 0), (0, 1, 0), 20, W / H, 0.1, 10.0)
    img, st = path_trace(scene, cam, W, H, spp, rng, max_bounces=32)
    print(f"  {W}x{H} @ {spp} spp: {st.rays:,} ray segments x {n} spheres = "
          f"{st.rays * n / 1e9:.2f} G sphere tests in {st.seconds:.1f} s (CPU, brute force)")
    hist = st.bounce_hist / st.bounce_hist.sum()
    print(f"  mean segments per path = {st.rays / st.paths:.2f}  (lesson 5 §5.3 assumes ~3)")
    save_image("lab4_rtiow_brute", img)
    top = img[:10].reshape(-1, 3).mean(axis=0)
    check(top[2] > top[0], f"sky at the top is blue-white {top.round(2)} — not 'warm golden' (§4.5)")
    return scene


def main():
    rng = np.random.default_rng(4)
    exp_4_1()
    exp_4_2(rng)
    exp_4_3()
    exp_4_4(rng)
    exp_4_5(rng)


if __name__ == "__main__":
    main()
