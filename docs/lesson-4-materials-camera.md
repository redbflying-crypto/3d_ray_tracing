# Lesson 4 — Materials, a real camera, depth of field

*Read this, then build `steps/04_full_scene.cu` — the course capstone image.*

## 4.1 Materials without vtables

A CPU renderer would make `Material` a base class with a virtual
`scatter()`. **Virtual dispatch on the GPU is slow and data-hostile** —
no POD, no `cudaMemcpy`, indirect calls that wreck warp cohesion.
The CUDA-idiomatic pattern is a **tagged POD + switch**:

```cuda
enum MatType { MAT_LAMBERTIAN, MAT_METAL, MAT_DIELECTRIC };

struct Material {          // 24 bytes, trivially copyable
    MatType type;
    Vec3   albedo;
    float  fuzz;           // metal only
    float  ior;            // dielectric only
};

struct Sphere {            // geometry separated from material!
    Vec3  center;
    float radius;
    int   mat;             // index into a Material[] array
};
```

Geometry referencing materials by index — *that's how real engines do it*,
because thousands of objects share one material (and Lesson 6's acceleration
structures build over geometry, not materials).

## 4.2 The scatter interface

All materials answer the same question: *a ray hit this surface — what happens?*

```cuda
__device__ bool scatter(const Material& m, const Ray& in,
                        const HitRecord& rec,
                        Vec3& attenuation, Ray& scattered,
                        curandState* rng);
```

- return `false` → the ray is absorbed; path ends (`break` in the loop).
- `attenuation` → multiplies the throughput.
- `scattered` → becomes the next ray.

### Lambertian (diffuse)

Cosine-weighted hemisphere sample (Lesson 3), attenuate by albedo:

```cuda
Vec3 dir = rec.normal + random_unit_vector(rng);
if (length_squared(dir) < 1e-8f) dir = rec.normal;
scattered   = Ray{ rec.p, dir };
attenuation = m.albedo;
```

### Metal — reflect + fuzz

Reflection law, derived from "the angle of incidence equals the angle of
reflection":

$$\mathbf{R} = \mathbf{V} - 2(\mathbf{V}\cdot\mathbf{n})\,\mathbf{n}$$

```cuda
__device__ Vec3 reflect(const Vec3& v, const Vec3& n) {
    return v - 2.0f * dot(v, n) * n;
}
```

Fuzz = roughness: nudge the reflected direction by a random point in a small
sphere (radius `fuzz`). `fuzz = 0` → mirror, `fuzz = 1` → matte metal. Rays fuzzed *below* the surface are
absorbed (the `return` below), so rough metal **loses energy** — a white fuzz-1 sphere
reflects ~91% (Lab 4.4). Fine for RTIOW; microfacet models (GGX) do it properly.

```cuda
Vec3 r = reflect(unit_vector(in.dir), rec.normal);
scattered   = Ray{ rec.p, r + m.fuzz * random_in_unit_sphere(rng) };
attenuation = m.albedo;
return dot(scattered.dir, rec.normal) > 0;   // scattered below surface → absorb
```

### Dielectric — Snell, TIR, Schlick

Glass bends the ray by **Snell's law**: $\eta \sin\theta_{in} = \eta' \sin\theta_{out}$.
When **leaving** the denser medium (η > η′, e.g. glass → air), Snell's law demands
sin θ′ > 1 beyond the critical angle asin(η′/η) = 41.8° for glass: **total internal
reflection** — no refracted ray exists, all light reflects. Entering glass never totally
reflects (Lab 4.1). The split
between reflection/refraction at other angles is handled by **Fresnel**, with
Schlick's polynomial approximation:

```cuda
__device__ float schlick(float cosine, float ratio) {
    float r0 = (1.0f - ratio) / (1.0f + ratio);
    r0 = r0 * r0;
    return r0 + (1.0f - r0) * powf(1.0f - cosine, 5.0f);
}

// in scatter():
float ratio = rec.front_face ? (1.0f / m.ior) : m.ior;  // outside→in vs in→out
Vec3  ud    = unit_vector(in.dir);
float cos_t = fminf(dot(-ud, rec.normal), 1.0f);
float sin_t = sqrtf(1.0f - cos_t * cos_t);
bool  tir   = ratio * sin_t > 1.0f;                     // can't refract
Vec3  dir   = (tir || schlick(cos_t, ratio) > rnd(rng))
                  ? reflect(ud, rec.normal)             // mirror
                  : refract(ud, rec.normal, ratio);     // bend (see code)
attenuation = Vec3(1,1,1);                              // clear glass
```

Caveat: inside the glass, Schlick should use the cosine on the *less dense* side (cos θₜ).
RTIOW passes cos θᵢ on both sides, which underestimates reflection near the critical angle
by up to 0.34 (Lab 4.3).

`refract()` builds the bent direction from its perpendicular and parallel components — full derivation in the code comments; it's two dot products and
a sqrt.

## 4.3 A real camera: look-at, field of view, depth of field

Three upgrades to the pinhole of Lesson 2, all in `steps/04_full_scene.cu`:

1. **Look-at basis** — build an orthonormal frame `w,u,v` from
   eye, target, and up-vector: `w = normalize(eye−target)` (backward),
   `u = normalize(cross(up, w))` (right), `v = cross(w, u)` (up).
   Every ray direction is a combination of these.
2. **Vertical field of view** — `viewport_h = 2·tan(vfov/2)`; width from the
   aspect ratio. `vfov = 20°` telephoto vs `90°` Quake-style.
3. **Depth of field = fake bokeh** — real lens: sample a random point on a
   disk of radius `aperture/2` (in the u,v plane), start the ray there, aim
   it at the same target point on the *focus plane*. Everything at
   `focus_dist` is sharp; nearer/farther gets blurry. A few lines of camera code — and it's what makes product shots and cinematics look
   photographic.

## 4.4 The scene: one ground, three heroes, ~470 minions

The classic "500 objects" scene (from *Ray Tracing in One Weekend*):

- ground sphere r=1000 (lambertian 50% grey)
- **glass** hero `r=1` at (0, 1, 0), resting on the ground (ior 1.5)
- **matte brown** hero at `(-4, 1, 0)`
- **metal** hero at `(4, 1, 0)`, `fuzz 0.0`
- a 22×22 grid of random small spheres: 80% diffuse (random warm albedo),
   15% metal (random fuzz), 5% glass.

Generated on the **host** with a seeded LCG (not `rand()` — the LCG keeps the scene byte-identical across platforms/runs — *provided* each `frand()` call is
its own statement, because C++ does not fix the evaluation order of function arguments;
reproducibility is gold when comparing renderers). Then:

```cuda
cudaMalloc(&d_spheres, n * sizeof(Sphere));
cudaMemcpy(d_spheres, spheres.data(), ..., cudaMemcpyHostToDevice);
```

477 spheres ≈ 10 KB. That would still *fit* in 64 KB of `__constant__` memory, but we
use global memory: once Lesson 5's BVH makes the lanes of a warp read *different*
spheres, the constant cache serializes them, while L1/L2 serve scattered reads well.

## 4.5 Build & the moment of truth

```
cd steps
nvcc -O3 -arch=sm_75 -o 04_full_scene.exe 04_full_scene.cu
04_full_scene.exe 800 450 200        # width height samples
```

What you should see (if you know the RTIOW book cover — that image): a
blue-to-white sky gradient, sharp glass sphere with a refracted upside-down
world inside it, matte brown ball, chrome ball mirroring the scene, a field
of little spheres going hazy into the distance. 200 samples is clean; 64 is
"game-like".

Then run `05_bvh.cu` (Lesson 5) — same image, and a printed timing
comparison that will make you believe in trees.

## 4.6 Exercises

1. Emissive material: add `MAT_EMISSIVE` that *adds* `albedo` to `radiance`
   and returns `false`. Put a big bright sphere in the sky → area lights and
   visible light sources (watch the noise, reread Lesson 3.9 #2).
2. Fuzz the metal hero to 0.3 and 1.0 — mirror → pot-metal.
3. Widen the aperture to 2.0 and move focus to the far minions — cinematic.
4. Convert `Material` to SoA arrays (`type[]`, `albedo[]`, ...) — Lesson 5
   explains why that sometimes helps. Measure it.


---

**Verify it in Python:** `python labs/lab4_materials.py` — TIR direction, a property test of `refract()`, Schlick vs exact Fresnel, white-furnace energy tests, and a render of this scene.
