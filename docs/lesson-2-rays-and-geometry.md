# Lesson 2 — Ray math and sphere intersection

*Read this, then build `steps/02_sphere_normal.cu`.*

## 2.1 A ray is one line of math

$$\mathbf{P}(t) = \mathbf{O} + t\,\mathbf{D}$$

Origin `O`, direction `D`, and `t` — *distance along the ray* (if `D` is
normalized, `t` is in world units). That's the whole object. Everything in ray
tracing is: **solve for `t` where something interesting happens.**

```cuda
struct Ray { Point3 origin; Vec3 dir; };
__host__ __device__ Point3 ray_at(const Ray& r, float t) {
    return r.origin + r.dir * t;
}
```

Camera → we will spawn one ray per pixel through a virtual "viewport". The classic pinhole
camera is four vectors. **The viewport must have the image's aspect ratio** — 2 units high,
2·W/H wide — or every sphere comes out stretched (Lab 2.1 measures the 0.885 squash the
first edition of this course had with a 4×2 viewport on a 16:9 image):

```cuda
Ray get_ray(float u, float v) {   // u,v in [0,1] over the screen
    return { origin, lower_left + u*horizontal + v*vertical - origin };
}
```

## 2.2 Sphere intersection — the derivation (do it once by hand)

A point `P` is on a sphere of center `C`, radius `r` iff
$$(P - C)\cdot(P - C) = r^2$$

Substitute $P = O + tD$ and let $\mathbf{oc} = O - C$:

$$(tD + \mathbf{oc})\cdot(tD + \mathbf{oc}) - r^2 = 0$$
$$t^2 (D\cdot D) + 2t(\mathbf{oc}\cdot D) + \mathbf{oc}\cdot\mathbf{oc} - r^2 = 0$$

A quadratic in `t`: $at^2 + 2bt + c = 0$. Roots:

$$t = \frac{-b \pm \sqrt{b^2 - ac}}{a}$$

- Discriminant < 0 → ray **misses** the sphere.
- Two roots → ray enters and exits the sphere; you almost always want the
  **smaller positive** one.

In CUDA (note the "half-b" trick — avoids computing `b²/4` and a divide):

```cuda
__device__ bool hit_sphere(const Sphere& s, const Ray& r,
                           float t_min, float t_max, HitRecord& rec) {
    Vec3 oc      = r.origin - s.center;
    float a      = length_squared(r.dir);
    float half_b = dot(oc, r.dir);
    float c      = length_squared(oc) - s.radius * s.radius;
    float disc   = half_b*half_b - a*c;
    if (disc < 0.0f) return false;                       // miss
    float sqrtd  = sqrtf(disc);

    float root = (-half_b - sqrtd) / a;                  // near root
    if (root < t_min || root > t_max) {
        root = (-half_b + sqrtd) / a;                    // far root
        if (root < t_min || root > t_max) return false;
    }
    rec.t = root;
    rec.p = ray_at(r, root);
    Vec3 outward_normal = (rec.p - s.center) * (1.0f / s.radius);
    set_face_normal(rec, r, outward_normal);             // see 2.4
    rec.mat = s.mat;
    return true;
}
```

Use `sqrtf`, `fminf`, `fmaxf` — the **double-precision** versions are
crippled-to-1/32-speed on consumer GeForce cards. Game-developer rule: `float` everywhere, promote only when you can prove you need it.

Precision caveat: in float32 this formula loses accuracy for **small, distant** spheres —
`b²` and `ac` become nearly equal and cancel, then `-b - sqrt(disc)` cancels again. Lab 2.2
measures hit points off by 44% of the radius at 10,000 units; the stable formulation is
in *Ray Tracing Gems I*, ch. 7 (Haines et al.).

## 2.3 The `t_min` / `t_max` interval (affects *everything*)

Never ask "did the ray hit a sphere" — ask "did it hit **in this interval**".
Two critical uses:

- **`t_min = 0.001`** after a bounce: a ray starting *on* a surface will
  re-hit that same surface at `t ≈ 0` due to float rounding — the classic
  **"shadow acne"** bug. Nudge the interval start instead of the point. (A fixed epsilon depends on scene scale:
Lab 2.3 still finds 0.36% self-hits on the r = 1000 ground at `t_min = 0.001`. Production
renderers offset the *origin* along the normal by an amount proportional to |p| —
*Ray Tracing Gems I*, ch. 6.)
- **`t_max` tightens as you walk the scene**: keep the closest hit found so
  far; any later sphere must beat it. This *is* your intersection algorithm:

```cuda
__device__ bool hit_scene(const Ray& r, float t_min, float t_max,
                          const Sphere* spheres, int n, HitRecord& rec) {
    HitRecord tmp;
    bool hit_any = false;
    float closest = t_max;                 // <-- the interval tightens
    for (int i = 0; i < n; ++i) {
        if (hit_sphere(spheres[i], r, t_min, closest, tmp)) {
            hit_any = true;
            closest = tmp.t;               // next sphere must beat this
            rec = tmp;
        }
    }
    return hit_any;
}
```

This loop is O(n) per ray. Lesson 5 replaces it with a BVH; Lesson 6 replaces
it with an RT core. Notice how the *signature stays identical* — that's the
point.

## 2.4 Normals and front faces

The surface normal at the hit point of a sphere is trivial:
$\mathbf{n} = (P - C)/r$ — a unit vector by construction.

But is the ray *entering* or *exiting* the glass? Compare direction with the
outward normal:

```cuda
__device__ void set_face_normal(HitRecord& rec, const Ray& r,
                                const Vec3& outward) {
    rec.front_face = dot(r.dir, outward) < 0.0f;   // entering?
    rec.normal     = rec.front_face ? outward : -outward;
}
```

Storing a normal that always faces the incoming ray (plus a `front_face`
flag) makes refraction and shading clean in Lesson 4.

## 2.5 The `HitRecord` — your ray's "return value"

```cuda
struct HitRecord {
    Point3 p;          // where
    Vec3   normal;     // surface orientation
    float  t;          // how far
    bool   front_face; // entering or exiting?
    int    mat;        // which material (index into material array)
};
```

`struct` + plain values, no constructors with logic, no inheritance. That is
CUDA-idiomatic: data moves host↔device with a raw `cudaMemcpy`, so keep it a
**trivially copyable POD**.

## 2.6 Constant memory: broadcasting the scene

A few spheres are read by *every thread, identically* — the textbook use for
`__constant__` memory (64 KB, with its own cache; when all lanes of a warp read the *same* address — as they do
here, looping over sphere `i` together — the read is broadcast in one transaction):

```cuda
__constant__ Sphere c_spheres[MAX_SPHERES];   // device symbol
...
cudaMemcpyToSymbol(c_spheres, host_spheres, n * sizeof(Sphere));
```

Bigger scenes (Lesson 4: ~480 spheres, ~10 KB) move to plain global memory — not because
they don't fit (they do), but because once Lesson 5's BVH makes lanes read *different*
spheres, the constant cache serializes those reads, while L1/L2 handle scattered reads well.

## 2.7 Shading: normals are already pretty

Color by the normal ("normal debugging shading") — every engine has it, it
instantly shows geometry:

```cuda
Vec3 shade = (rec.normal + Vec3(1,1,1)) * 0.5f;   // maps [-1,1] → [0,1]
```

Miss the scene → vertical sky gradient (this *exact* sky becomes your light
source in Lesson 3):

```cuda
__device__ Vec3 sky(const Vec3& dir) {
    float t = 0.5f * (dir.y + 1.0f);
    return Vec3(1,1,1) + (Vec3(0.5f,0.7f,1.0f) - Vec3(1,1,1)) * t;
}
```

## 2.8 Exercises

1. Add a second sphere beside the first; confirm the `closest` logic picks
   the near surface on overlaps.
2. Add a checkerboard to the ground sphere (hint: `sin` of hit point
   components) — your first *procedural material*.
3. Break `t_min` on purpose: set it to 0 after bounces (Lesson 3) and watch
   acne appear.
4. Replace the hard `if (disc < 0)` return with `disc < 1e-6f` — what happens
   to grazing rays?


---

**Verify it in Python:** `python labs/lab2_ray_sphere.py` — normal shading with an on-screen roundness measurement, float32 cancellation in the quadratic, and self-intersection rates vs `t_min`.
