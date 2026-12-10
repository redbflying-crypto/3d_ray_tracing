# Faculty review: "Ray Tracing on RTX with CUDA" (course prepared by DeepSeek)

**Materials reviewed:** `README.md`, `docs/lesson-1` to `lesson-6`, `steps/01` to `05_*.cu`,
`optix/rtcore_hello.cu` + `CMakeLists.txt`, `tools/ppm_to_png.py`, and the export of the chat
in which DeepSeek wrote the course (not included in this repository).

**Method:** I read every line. I re-implemented each lesson's algorithm in Python/NumPy
(see [`labs/`](../labs/README.md)), using the course's exact scenes and the same arithmetic,
and turned every claim I could test into an automated check. Run `python labs/run_all.py`
to reproduce all 44 checks.

**Status (second edition):** the errata below have been applied to the course.
- **Code:** C1–C5 are fixed, plus two further OptiX build blockers found while fixing them:
  - the missing `optix_function_table_definition.h`;
  - OptiX programs compiled into the host executable. They are now built only in the
    `-ptx` pass.
- **Text:** M1–M12 and the minor items are corrected in the README and lessons.
- **Determinism:** step 04/05 scene generation (m13) is now deterministic.
- **Left as student exercises:** C6 (SAH builder), C7 (local RNG state) and C8 (stable
  ray/sphere) are documented in the lessons and in `05_bvh.cu`.
- **Originals:** kept in `review/original-deepseek/`.
- **Not compiled:** none of the code fixes has been compiled yet, because no MSVC is
  installed. Build the steps and the OptiX example once it is.

**Limitation:** I did **not** compile or run the `.cu` files. As the README notes, this machine
has no MSVC host compiler, so `nvcc` cannot build them yet. Findings about CUDA and OptiX code
come from reading it against the API, plus Python reproductions of the same math.
GPU timings in the course remain **unverified predictions**.

---

## 1. Verdict

| Criterion | Grade | One-line justification |
|---|---|---|
| **Relevance** to "ray tracing in CUDA for RTX" | **A−** | Excellent arc: software tracer → BVH → RT core. Same structure as the canonical sources. Stops short of real-time and triangles. |
| **Conceptual accuracy** (lessons) | **B−** | The narrative is right. About 25 factual errors, mostly minor; ~8 would teach a student something false (see §3). |
| **Code correctness** | **C+** | Steps 1–5 are plausible and mostly sound, but two render the wrong image. The OptiX example will not compile against the SDK it targets. |
| **Pedagogy** | **B** | Engaging, well paced, good exercises. No verification methodology, no light sources in the main path, no triangles until lesson 6. All performance figures are asserted, never measured. |
| **Overall** | **B−** | A strong first draft from a confident author. It needs an errata pass and a lab component before students use it. |

The course is essentially a CUDA port of Shirley's *Ray Tracing in One Weekend* (RTIOW).
Its steps 1–4 follow Roger Allen's NVIDIA blog post "Accelerated Ray Tracing in One Weekend
in CUDA" (2018) closely. That prior work should be cited. RTIOW is credited; Allen is not.

---

## 2. Relevance

**Strengths**

- **Correct conceptual spine.** Students learn that RT cores accelerate *traversal and
  intersection* only; materials, sampling and transport stay programmable. This is the most
  important idea for an RTX developer, and lessons 5→6 land it well.
- **GPU-idiomatic patterns are named and justified:** recursion → loop with throughput, tagged
  POD + `switch` instead of virtual functions, flat index-linked BVH, per-pixel RNG streams,
  progressive accumulation.
- **Hardware-specific setup is accurate for an RTX 2080 Ti:** sm_75, 68 SMs, 4352 cores,
  11 GB, 616 GB/s, 5.5 MB L2. The `-arch` table (sm_86/89/120) is correct.

**Gaps against what an RTX developer needs**

1. **No triangles until the last lesson.** RT hardware intersects triangles. Students should
   build a triangle BVH in lesson 5, not only spheres.
2. **No explicit light sources, next-event estimation (NEE) or multiple importance sampling
   (MIS).** These cause the largest variance differences in practice, and the course leaves
   them to exercises.
3. **No real-time loop.** Interop, a camera that moves, and temporal accumulation are only
   mentioned. For the stated audience ("3D game developer") this is the missing half.
4. **Wavefront vs. megakernel is never discussed.** This is the central architectural choice of
   GPU path tracers (Laine, Karras & Aila, HPG 2013). Lab 1 measures that the course's
   megakernel runs its bounce loop at **29% SIMT efficiency** on its own scene.
5. **No verification methodology:** no furnace tests, no reference images, no convergence
   plots. A student cannot tell a biased renderer from a correct one.
6. **The OptiX lesson is reading-only, and its code does not build** (§4). The course's climax,
   "meet the RT core", is not achievable as shipped.

---

## 3. Accuracy: errata

Severity levels:

- **Major:** teaches something false that a student will carry forward, or changes the output.
- **Minor:** imprecise or misleading wording.

"Lab" names the check that demonstrates the issue.

### Major

| # | Where | Course says | Correction | Lab |
|---|---|---|---|---|
| M1 | L3 §3.5 (line 115) | "Noise **variance** drops as 1/√N" | The **standard deviation** falls as 1/√N; the variance falls as 1/N. Measured slopes: −0.48 and −0.96. | 3.2 |
| M2 | L3 §3.7 (line 150), `03…cu:278` | Skipping gamma makes renders "washed-out grey" | It makes them **darker**: displayed luminance 0.276 vs 0.487 true. Washed-out grey comes from encoding *twice*. The course's sqrt is an approximation; the standard is the sRGB transfer curve. | 3.4 |
| M3 | L3 §3.1 (line 30) | `MAX_BOUNCES = 16` is fine, "the tail contributes almost nothing" | The truncation bias is ρ¹⁶: **−18.5% at albedo 0.9, −44% at 0.95**. Russian roulette removes it exactly. Teach it as a *correctness* tool, not a speed trick. | 3.3b |
| M4 | L4 §4.2 (line 85) | TIR happens "when **entering** a denser medium" | It happens only when **leaving** the denser medium, beyond asin(1/n) = 41.8° for glass. The code is correct; the text is backwards. | 4.1 |
| M5 | L5 §5.3 | Brute force "dies on memory… every sphere of every ray is a scattered global read" | The opposite. In the brute-force loop all 32 lanes read the *same* sphere `i` at the same time: a broadcast, cache-resident read (10 KB). The loop is **compute-bound**. Scattered reads are the *BVH's* problem. | — |
| M6 | L5 §5.3–5.4 | "Sort space, not objects", the same idea as "Quake's BSP" | A BVH partitions **objects**, not space; that is its defining difference from a BSP or k-d tree. | — |
| M7 | L5 §5.4 (lines 64–65), README, `05_bvh.cu:2` | "~7 boxes + 2–3 leaves… ~30× less work"; "10–50× faster" | Measured on the course's own scene and builder: **38.5 boxes + 10 spheres per camera ray, about 10× fewer tests.** The r = 1000 ground sphere makes Y the "longest axis", so the root splits a pile of ties (§5 below). Binned SAH reaches 22×. | 5.1, 5.3 |
| M8 | L5 §5.8 (lines 185–186) | BLAS "never rebuilt", TLAS "refit every frame" | Inverted. Deforming or skinned BLASes are refit or rebuilt every frame. The small TLAS is usually *rebuilt* every frame. | 6.3 |
| M9 | L6 §6.4 (line 109) | "RT cores trace triangles… in OptiX you'd tessellate" the spheres | OptiX has supported custom primitives (AABB + `__intersection__`, traversal still on the RT core) since 7.0, and **built-in spheres** (`OPTIX_PRIMITIVE_TYPE_SPHERE`) since 7.5. Tessellating costs 21 MiB at 1,280 triangles per sphere and is still visibly inexact. | 6.2 |
| M10 | L6 §6.3 (line 63) | `optixAccelBuild`: "the BVH gets built, possibly on RT cores" | Builds run on the SMs (CUDA cores). RT cores only *traverse* and *intersect*. | — |
| M11 | L6 §6.3/§6.6, README:139 | OptiX "7.x, 8.x or 9.x all work" | `optixModuleCreateFromPTX` was deprecated in 7.7 and **removed in 8.0**. The CMake default is SDK 8.1.0. See C3. | — |
| M12 | L4 §4.4 (line 150), `04…cu:398` | ~490 spheres ≈ 10 KB is "too big for `__constant__`" | 10 KB fits easily in 64 KB of constant memory. The real reason to leave it: once a BVH makes lanes read **different** spheres, the constant cache serializes those reads. | — |

### Minor

| # | Where | Issue |
|---|---|---|
| m1 | L1 §1.6, `01…cu:39` | "361,600 threads": the launch creates **371,200** threads, and 360,000 of them own a pixel (Lab 1.1). |
| m2 | L1 §1.2 | Divergence leaves "half the lanes idle": it leaves the non-taking lanes idle, anywhere from 1 to 31. |
| m3 | L1 §1.7 ex. 3 | "Don't launch at all — verify errors are reported": skipping a launch produces no error. The exercise is incoherent. |
| m4 | L3 §3.2 | "Each CUDA thread has a tiny fixed stack… GPUs hate recursion": device recursion is supported. The stack is configurable (`cudaLimitStackSize`). The real costs are local-memory traffic and divergence. |
| m5 | L3 §3.3 | `curand_init` per-pixel subsequence is "one cheap init call": skip-ahead by 2⁶⁷ per subsequence is **expensive** (cuRAND documents this). Use Philox, or per-pixel seeds with subsequence 0, or a hash-based RNG. Also, steps 3–5 use the state in place in global memory instead of copying it to a local variable. |
| m6 | L3 §3.4, `03…cu:194` | `n + random_unit_vector` "approximates" cosine sampling: it is **exact** (Lab 3.1 gives the proof and a KS test). |
| m7 | L3 §3.9 ex. 2 | A black sky plus a bright sun sphere is not "NEE's poor cousin". It is plain path tracing *without* NEE, which is why it is noisy. |
| m8 | L3 §3.6 / all steps | `u = (ix + ξ)/(W−1)` overshoots the viewport by one pixel; use `/W`. |
| m9 | L4 §4.2 / `04…cu` | `schlick(cos_i)` is used on both sides of the interface. Leaving glass it should use cos θₜ: error up to **0.34** in reflectance near the critical angle (Lab 4.3). It is RTIOW's simplification; say so. |
| m10 | L4 / `04…cu:166` | Fuzzy metal kills rays scattered below the surface, so it **loses energy**: a white fuzz-1 sphere reflects 91% (Lab 4.4). Fine for RTIOW, but call it non-physical. |
| m11 | L4 §4.4 | The glass hero is at (0,1,0), not "at origin". The scene has 477 spheres, not ~490. |
| m12 | L4 §4.5 | "Warm golden sky": the sky is blue-white (Lab 4.5). |
| m13 | `04…cu:326`, L4 §4.4 | "Byte-identical scene on every machine": `Point3 center(a + 0.9f*frand(), …, b + 0.9f*frand())` evaluates constructor arguments in an **unspecified order** in C++. Use brace-init or separate statements. |
| m14 | L5 §5.1 | "Nanosecond timers": `cudaEvent` resolution is about 0.5 µs. |
| m15 | L5 §5.4 | "Pointer-chasing across PCIe is death": no pointer crosses PCIe. Host pointers are simply invalid on the device, and indices are relocatable and compact. |
| m16 | L5 §5.5 | "Mrays/s = pixels × samples / time" counts **paths**, not rays (2.65 segments per path in this scene, Lab 4.5). |
| m17 | L5 §5.5 | "Byte-identical image" between BVH and brute force: true up to closest-hit ties. The checksum comparison in `05_bvh.cu` is a weak proof; compare per pixel. |
| m18 | L5 / `05…cu:230` | "*Ray Tracing Gems* ch. 3" for the robust slab test: the relevant reference is Majercik et al., JCGT 2018, or *RTG II* ch. 2. |
| m19 | L5 §5.6 | `Sphere` is "20 bytes with padding": 20 bytes, no padding, and not 16-byte aligned, so no vectorized loads. |
| m20 | L6 §6.1 | The RT core's triangle test is "Möller–Trumbore-style": NVIDIA has not published it. The defining property is **watertightness**; float32 Möller–Trumbore leaks 1.6% of rays aimed at a shared edge (Lab 6.1). |
| m21 | L6 §6.3 | PTX is "LLVM-style IR": PTX is NVIDIA's virtual ISA. NVVM IR is the LLVM-based one. OptiX ≥ 7.7 also accepts OptiX-IR. |
| m22 | L6 §6.3 | "Recursion still forbidden": OptiX allows recursive `optixTrace` up to `maxTraceDepth` (31). Iteration is preferred, not required. |
| m23 | README:116 | "denoising (ReSTIR/optix_denoiser)": ReSTIR is a *resampling* (sampling) technique, not a denoiser. |
| m24 | README:129 | "Eric Haines, *Ray Tracing: The Rest of Your Life*": the author is **Peter Shirley**. |
| m25 | L6 §6.5 | The game pipeline is dated. Cyberpunk's RT Overdrive uses DLSS Ray Reconstruction in place of a separate denoiser, and the "G-buffer decides which pixels need rays" step is muddled. |

---

## 4. Code defects

| # | File | Defect | Effect | Fix |
|---|---|---|---|---|
| C1 | `steps/01_first_light.cu:52` | `v = iy/(H−1)` runs 0→1 from the **top** row, so `bottom + (top−bottom)·v` puts white at the top | The first image is upside down, and contradicts its own comment (Lab 1.2) | `v = (H−1−iy)/(H−1)`, as step 02 already does |
| C2 | `steps/02…cu:199`, `03…cu:227`, `optix/rtcore_hello.cu:~60` | A 4×2 viewport (2:1) mapped onto an 800×450 (16:9) image | Spheres are squashed horizontally: measured width/height **0.885** (Lab 2.1) | Viewport width = 2·W/H |
| C3 | `optix/rtcore_hello.cu:203` | `optixModuleCreateFromPTX` | **Does not compile** on OptiX 8.x/9.x (the CMake default is 8.1.0) | `optixModuleCreate` (7.7+) |
| C4 | `optix/rtcore_hello.cu:246–248` | `optixProgramGroupGetStackSize(group, &ss, context)` | Wrong in every version: the third parameter, added in 7.7, is an `OptixPipeline`; earlier versions take two arguments | Pass `pipeline`, or use `optixUtilAccumulateStackSizes` |
| C5 | `optix/rtcore_hello.cu:254` | `optixPipelineSetStackSize(pipeline, dss, css*2, 0, 1)` | Arguments are (DC-from-traversal, DC-from-state, **continuation**, depth). The continuation stack is set to **0**: likely stack overflow or an exception at launch | Use `optixUtilComputeStackSizes(...)`, then `(dcTrav, dcState, continuation, 1)` |
| C6 | `steps/05_bvh.cu:180–220` | Median split on the longest axis of *primitive* bounds | The r = 1000 ground sphere wrecks the tree: Y-axis root split over tied centers, ground leaf at depth 7, 38 boxes per ray (Lab 5) | Binned SAH, or keep the ground out of the BVH (a plane): 48 → 28 tests per ray (Lab 5.4) |
| C7 | `steps/03–05`, `render*()` | `curandState* rng = &states[p]` used in place | Every `curand_uniform` call reads and writes global memory | `curandState s = states[p]; …; states[p] = s;` |
| C8 | `steps/0x`, `hit_sphere` | Half-b quadratic in float32 with no stable formulation | Hit points off by 44% of the radius for a small sphere 10⁴ units away (Lab 2.2). A 1000-unit ground sphere also needs a scene-dependent t_min: 0.36% residual acne at t_min = 10⁻³ (Lab 2.3) | RTG I ch. 7 (stable ray/sphere); RTG I ch. 6 (offset the origin along the normal) |

---

## 5. The most instructive finding

The course's BVH chapter promises ~7 node visits per ray. On the course's own scene, the
course's own builder produces this root:

```
root box extent [2000, 2002, 2000]   <- dominated by the ground sphere (r = 1000)
longest axis    = Y                  <- 473 of 477 centres have y = 0.2 (ties!)
root.left  box  [2000, 2000, 2000]   <- ground + an arbitrary half of the field
root.right box  [21.6, 2.0, 22.0]    <- the other arbitrary half, spanning the whole field
```

Every level that contains the ground repeats this. The result is 38.5 box tests per camera ray
instead of ~7. The SAH builder isolates the ground at depth 1 and halves the work (Lab 5).
The lesson to teach is **don't predict, measure**, and this example teaches it better than the
original text did.

---

## 6. Recommendations

1. **Apply the errata.** Fix C1–C5 before anyone runs the code; C3–C5 block the OptiX lesson
   entirely.
2. **Add the Python labs** (`labs/`, delivered with this review) as a required "verify"
   companion to each lesson. They run on any laptop in under two minutes, need no GPU, and
   turn every claim into a measurement.
3. **Restructure lessons 3–5:**
   - Write the rendering equation and the Monte Carlo estimator *f·cos/p* explicitly in L3.
   - Add emissive surfaces, NEE and MIS as a core lesson, not an exercise.
   - Introduce triangles (watertight test) and SAH in L5.
4. **Add a GPU-architecture lesson on megakernel vs. wavefront** (Laine et al. 2013) and on
   SER. The SIMT-efficiency numbers from Lab 1/3 motivate it.
5. **Finish the OptiX lesson as a lab.** Port step 04's transport loop into `__raygen__`, using
   built-in spheres. That is the "same code, hardware traversal" payoff the course promises.
6. **Cite prior work:** Allen (NVIDIA, 2018); Laine/Karras/Aila (HPG 2013); Woop/Benthin/Wald
   (JCGT 2013); Haines et al. and Wächter & Binder (*Ray Tracing Gems* I, ch. 7 and ch. 6).

*Reviewer's note:* the generated text has a recognizable failure mode. It is fluent and
confident, and it is wrong exactly where a claim is *quantitative* (counts, rates, speed-ups,
versions) or *directional* (denser/less dense, darker/lighter, rebuild/refit). Those are the
claims a lab can check, which is why the enhancement below is labs rather than more prose.
