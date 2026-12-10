# Lesson 3 — Monte Carlo path tracing on the GPU

*Read this, then build `steps/03_progressive_paths.cu`.*

This is the lesson that turns a ray *caster* into a ray *tracer*. Everything
before was geometry; this is *light*.

## 3.1 What a path tracer actually computes

The light reaching your eye (a pixel) is an integral — the Rendering Equation.
Solving it analytically: hopeless. **Monte Carlo:** fire a random ray through
the pixel, let it bounce around the scene following the laws of reflection,
and multiply up what survives. Do that a few hundred times, average —
converge to the right answer. It's how film renderers and (with aggressive
denoising) games both work.

The random walk of one sample:

```
ray = camera → pixel (+jitter)
color = 0, weight = 1
loop up to N bounces:
    if ray hits nothing:        color += weight * sky(ray) ; break
    bounce diffusely (random)   weight *= surface albedo
    ray = scattered ray
```

The `weight` is called **throughput**. Watch it shrink: 50% per bounce on a
grey wall means 4 bounces in, only 6% of the light is still alive. In *dark* scenes the tail beyond 16 bounces is negligible — but a hard cut-off drops a
fraction ρ¹⁶ of the light, and for bright surfaces that is not small: **18.5% at albedo
0.9, 44% at 0.95** (snow, white interiors; Lab 3.3b). **Russian roulette** (exercise 3)
ends paths early *without* that bias.

## 3.2 The GPU rewrite: recursion → iteration

The CPU textbook version is *recursive*:

```cpp
Color trace(Ray r, int depth) {
    if (!hit(r)) return sky(r);
    Ray scattered; Color atten;
    if (!scatter(r, rec, atten, scattered)) return 0;
    return atten * trace(scattered, depth-1);   // ← the problem
}
```

**GPUs dislike this.** CUDA does support device recursion, but every level spills a frame
to the per-thread stack in slow local memory, the stack size is one launch-wide limit
(`cudaLimitStackSize`), and two million threads multiply all of it. The function is
tail-recursive, so the professional rewrite is a loop, exactly the pseudocode above:

```cuda
Vec3 radiance(0,0,0), throughput(1,1,1);
for (int b = 0; b < MAX_BOUNCES; ++b) {
    HitRecord rec;
    if (!hit_scene(ray, 0.001f, 1e30f, ...)) {
        radiance   += throughput * sky(ray.dir);   // ← accumulate, don't recurse
        break;
    }
    Vec3 atten; Ray next;
    if (!scatter(rec, ray, atten, next, rng)) break;  // absorbed
    throughput *= atten;
    ray = next;
}
accum[pixel] += radiance;
```

`emitted + throughput * bounce` accumulated into `radiance`, attenuated by
`throughput` — this **iterative-with-throughput** pattern is the standard structure of GPU path tracers
(the OptiX samples included). Burn it in.

## 3.3 Random numbers: cuRAND, one state per pixel

`rand()` is host-side and stateful — **never call it in a kernel.** The CUDA
way: a `curandState` (XORWOW generator, 48 bytes) per pixel, living in global
memory, initialized once:

```cuda
__global__ void init_rng(curandState* states, int n) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n) return;
    // seed, subsequence (each pixel gets an independent stream!), offset
    curand_init(2024u, p, 0, &states[p]);
}
...
float r = curand_uniform(&states[pixel]);   // (0,1]
```

The *subsequence* argument is the important one: every pixel gets a
statistically independent stream. It is **not** cheap: each subsequence is a skip-ahead of
2⁶⁷ numbers, so `init_rng` can cost more than a whole frame. Faster options:
`curandStatePhilox4_32_10_t`, or a small hash RNG (PCG) seeded from (pixel, frame).
Also copy the state into a local variable at kernel start and store it back at the end —
used in place, every draw is a global-memory round-trip.

Lambertian bounce — sample a direction in the hemisphere around the normal:

```cuda
__device__ Vec3 random_unit_vector(curandState* s) {
    while (true) {
        Vec3 p = Vec3(rnd(s), rnd(s), rnd(s)) * 2.0f - 1.0f; // in [-1,1]³
        if (length_squared(p) < 1.0f) return p * (1.0f / sqrtf(length_squared(p)));
    }
}
// diffuse scatter direction (cosine-weighted, see 3.5):
Vec3 dir = rec.normal + random_unit_vector(rng);
if (length_squared(dir) < 1e-8f) dir = rec.normal;  // grazing → degenerate
```

## 3.4 Why cosine sampling is *free* lighting

Sampling directions proportional to $\cos\theta$ (which "normal + random unit vector" produces *exactly* — Lab 3.1 tests and proves it) has a beautiful property: the rendering equation's
$\cos\theta/\pi$ **cancels against the sampling pdf**, and diffuse bounces
reduce to `throughput *= albedo`. Choose a different sampling distribution and
you must divide by the pdf — that's importance sampling, and it's an *optimization* topic,
not a correctness one. In formulas, the Monte Carlo estimator of the reflected light is

$$L_o \approx \frac{1}{N}\sum_{k=1}^{N} \frac{f_r\,L_i(\omega_k)\cos\theta_k}{p(\omega_k)},\qquad f_r=\frac{\rho}{\pi},\; p=\frac{\cos\theta}{\pi}\;\Rightarrow\;\text{each term} = \rho\,L_i(\omega_k).$$

## 3.5 Progressive rendering — one sample per launch

The noise — the **standard deviation** — drops as $1/\sqrt{N}$ (the variance as $1/N$),
so 100× less noise costs 10,000× the samples. Lab 3.2 fits both slopes. So we render **one sample per pixel per kernel launch** and
accumulate in a float buffer:

```cuda
accum[pixel] += radiance;              // kernel adds ONE sample
...
final = accum[pixel] / samples_so_far; // host divides when saving
```

This *is* the progressive refinement every renderer has (and the temporal
accumulation every real-time engine does between moving frames — then a
denoiser cleans the low-sample image; you're building the undenoised part).

## 3.6 Anti-aliasing is a two-character change

Fire the ray at `(pixel + random jitter)` instead of the pixel center:

```cuda
float u = (ix + rnd(rng)) / width;                 // covers [0,1) exactly
float v = (height - 1 - iy + rnd(rng)) / height;   // v: bottom→up
```

Monte Carlo turns jaggy edges into (converging) soft edges. No post-filter
needed — same trick as path tracing itself.

## 3.7 Gamma correction (why your renders look wrong without it)

Monitors decode values with the sRGB curve (≈ a 2.2 power). Encode your linear-light
result with its inverse; the *square root* (gamma 2) is RTIOW's approximation:

```cuda
c = sqrtf(clamp(accum/samples, 0, 1));   // gamma ≈ 2 — RTIOW standard
```

Skip it and your image is far too **dark**: linear 0.5 is displayed at 21% brightness
(Lab 3.4). Encode *twice* and it looks washed-out grey. The exact encoding is the
piecewise sRGB function (`encode()` in `labs/rtlab.py`).

## 3.8 The code

`steps/03_progressive_paths.cu` renders the Lesson-2 scene *path-traced*:
soft sky illumination, albedo colors, 16 bounces, progressive accumulation,
`[samples]` on the command line. The scene is in `__constant__` memory
(4 spheres), RNG states in global. Build and watch convergence:

```
nvcc -O3 -arch=sm_75 -o 03.exe 03_progressive_paths.cu
03.exe 32      ← still noisy
03.exe 512     ← smooth
```

## 3.9 Exercises

1. Count average bounce length per pixel into a debug buffer — visualize how
   long paths survive (this is "firefly" debugging).
2. Replace the sky with black and add one bright "sun" sphere → paths now find the light only by chance; watch the noise explode. That is exactly the
problem *next-event estimation* (shadow rays aimed at the light) and MIS solve.
3. Add Russian Roulette: after bounce 3, kill paths with probability
   `1 - max(throughput)`, and compensate survivors by dividing by the survival
   probability. Unbiased, faster — the standard trick. Reproduce Lab 3.3b's furnace numbers on the GPU.
4. Try `MAX_BOUNCES = 4` vs `64` — where does the image visibly change?


---

**Verify it in Python:** `python labs/lab3_monte_carlo.py` — cosine-sampling test, convergence slopes, two furnace tests (including the MAX_BOUNCES bias), and gamma on a monitor model.
