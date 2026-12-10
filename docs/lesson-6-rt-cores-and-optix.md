# Lesson 6 — RT cores and OptiX: meeting the hardware

*Read this, then study `optix/rtcore_hello.cu`.*

## 6.1 What an RT core physically is

In 2018, Turing (your 2080 Ti!) put a fixed-function **RT core** inside each SM, beside its
FP32 cores. It does two kinds of test, at absurd rates:

1. **Ray ↔ AABB slab tests** (your `hit_aabb` — Lesson 5.4)
2. **Ray ↔ triangle intersection** — *watertight*: rays cannot slip between two triangles
   that share an edge. NVIDIA has not published the exact algorithm; Lab 6.1 shows why
   watertightness matters (float32 Möller–Trumbore leaks 1.6% of edge rays).

plus the traversal state machine to walk a BVH without bothering the CUDA
cores. The SM issues "trace this ray," goes off and shades other pixels, and
the RT core comes back with "closest hit: triangle 47, t=12.3, barycentrics
(u,v)."

Consequences:

- **Box/triangle tests leave your C++ world entirely.** No warp divergence
  in the inner loop — the hardware walks the tree for all rays in flight.
- **Your shading is still CUDA.** Materials, sampling, denoising, the
  transport loop — everything from Lessons 3–4 — is still your code, called
  back per hit. That's why you learned it first.
- Generation notes: Turing = 1st gen (yours); Ampere (RTX 30) ≈ 2×; Ada
  (RTX 40) adds **Shader Execution Reordering** + opacity micromaps (alpha-
  tested foliage without any-hit pain); Blackwell adds hardware for clustered geometry ("Mega Geometry") and linear swept spheres
for hair. All use the same programming model below.

## 6.2 Three doors to the RT cores

| API | Ecosystem | You'd pick it for |
|---|---|---|
| **OptiX 7/8/9** | CUDA (the one in this course) | research, offline/pro renderers, film tools — pure CUDA, no windowing |
| **DXR** | DirectX 12 | Windows games, Unreal/Unity |
| **VK_KHR_ray_tracing_pipeline / ray_query** | Vulkan | cross-platform games |

They share one mental model — learn it once, use it three ways:

```
BLAS  — per-object triangle BVH, built once, opaque
TLAS  — top-level BVH over instances (transforms, motion)
programs you write:
  __raygen__        "make rays" (your Lesson 1/4 camera code)
  __closesthit__    "shade the hit" (your Lesson 4 scatter())
  __anyhit__        optional alpha-test hook
  __miss__          background / sky (your sky() function)
SBT — shader binding table: which hit-program runs for which geometry
payload — registers/pointers you attach to a ray (your HitRecord, minimized)
```

## 6.3 OptiX, the 30,000-foot tour (full source: optix/rtcore_hello.cu)

Host side, once — pure CUDA code, no magic:

```
optixInit()                       // load the API function table
optixDeviceContextCreate(...)     // like a CUDA context
nvcc -ptx your_shaders.cu         // your device code → PTX (NVIDIA's virtual ISA) or OptiX-IR
optixModuleCreate(...)            // OptiX compiles it (optixModuleCreateFromPTX before 7.7)
optixProgramGroupCreate(...)      // bind __raygen__/__miss__/__closesthit__
optixPipelineCreate(...)          // link into a callable pipeline
optixAccelBuild(...)              // ★ THE BVH GETS BUILT — by CUDA kernels on the SMs;
                                  //   RT cores only TRAVERSE it
SBT records                       // "triangle mesh #1 → material program #2"
optixLaunch(pipeline, ..., W, H, 1)   // like kernel<<<>>>, but traced
```

Device side — your code, in your `.cu`:

```cuda
extern "C" __global__ void __raygen__rg() {
    uint3 idx = optixGetLaunchIndex();               // like threadIdx
    Ray  ray  = make_camera_ray(idx);                // Lesson 4 math, verbatim
    unsigned int p0, p1, p2;                         // payload: rgb
    optixTrace(params.handle,                        // the TLAS
                toFloat3(ray.origin), toFloat3(ray.dir),
                0.0f, 1e30f, 0.0f,                   // tmin, tmax, rayTime
                0xFF, OPTIX_RAY_FLAG_NONE,           // mask, flags
                0, 0, 0,                             // SBT offsets
                p0, p1, p2);                         // ← payload
    write_pixel(idx, unpack(p0, p1, p2));
}

extern "C" __global__ void __miss__ms() {            // your sky() from L2
    ...
    optixSetPayload(0, sky_r); ...
}

extern "C" __global__ void __closesthit__ch() {      // your scatter() from L4
    // geometry from hardware: no hit_scene(), no hit_aabb(), no loop!
    float2 bary = optixGetTriangleBarycentrics();
    ...
}
```

Read `__closesthit__ch()` and let it sink in: **the entire Lesson 5 — the
BVH, the slab test, the traversal stack, the divergence — is gone.**
It's inside the driver now. `optixTrace` is a hardware dispatch.

What survived verbatim from your five lessons: camera math (L2/L4), the
iterative transport loop (L3 — recursion through `optixTrace` is *allowed* up to `maxTraceDepth` ≤ 31, but the
loop in raygen is faster and is what the OptiX samples do), materials (L4), accumulation (L3), gamma (L3). *That's the value of
starting with raw CUDA: OptiX is not a new language — it's a faster
`hit_scene()`.*

## 6.4 Why hardware still loses (sometimes) to your CUDA

RT cores intersect **triangles** in hardware — your scenes are **spheres**. You do *not*
need to tessellate them: Lab 6.2 shows 1,280 triangles per sphere still leave visible error
and cost 21 MiB for this scene. OptiX offers **built-in spheres**
(`OPTIX_PRIMITIVE_TYPE_SPHERE`, since 7.5) and **custom primitives**: you supply AABBs, the
RT core still traverses the BVH, and your `__intersection__` program — step 05's
`hit_sphere`, nearly verbatim — runs on the SM for each candidate. That per-candidate SM
work is why triangles remain the fastest primitive; very unusual workloads can still be
faster in raw CUDA.

## 6.5 Real-time path tracing — the actual game pipeline

Roughly what path-traced games such as Alan Wake 2 and Cyberpunk 2077's RT Overdrive mode
do per frame (frame generation helps them reach high frame rates):

1. Rasterize a G-buffer — primary visibility is usually still rasterized.
2. 1–3 diffuse + shadow rays/pixel through **DXR + SER** — like your kernel,
   at 1 spp.
3. **ReSTIR** — reservoir sampling: reuse temporal/neighbor samples; your
   `accum[]` idea with statistical muscle.
4. **Denoiser** — hand-tuned (e.g. NVIDIA NRD) or neural; Cyberpunk now uses DLSS
   *Ray Reconstruction*, which merges denoising into the upscaler.
5. **DLSS** — upsample 1080p→4K with tensor cores; frees budget for step 2.

Every one of those five is "a CUDA program plus data flow" — you now speak
that language end to end.

## 6.6 Running the OptiX example (needs the free SDK)

1. Download the **OptiX SDK** (free, NVIDIA developer account):
   https://developer.nvidia.com/optix — 7.3 or newer (8.x/9.x recommended), with a driver
   that supports it: since OptiX 7 the runtime ships *in the driver*, the SDK is headers.
2. Point CMake at it: `cmake -DOPTIX_SDK="C:/ProgramData/NVIDIA Corporation/OptiX SDK 8.1.0" ..`
3. `rtcore_hello.cu` is written against the 7.3–9.x API and annotated line by line; the two
   calls whose signatures changed (module creation, stack sizes) are guarded by
   `OPTIX_VERSION`. Cross-check with the SDK's `optixHello` sample if your SDK
   drifted (APIs move slowly; headers are the source of truth).
4. It renders one triangle, hit-shaded with barycentric colors, over the
   sky — *the "hello world" of hardware ray tracing.* Everything after it
   is scale, not new concepts: more triangles, an SBT with many materials,
   and the transport loop from Lesson 3 inside `__raygen__`.

## 6.7 Where to go from here (a game-developer's ladder)

1. **Real camera controls**: CUDA↔OpenGL interop, ping-pong PBOs, re-render
   on mouse move at 1 spp + denoise — a real look-around tool in ~300 lines.
   (OptiX SDK sample `optixPathTracer` / Ingo Wald's optix7course on GitHub.)
2. **Triangles + a mesh loader**: drop tessellated spheres, load an OBJ
   (tinyobjloader, one header), build one BLAS per mesh + TLAS of instances.
3. **Lights**: emissive triangles + next-event estimation + MIS (PBRT, chapter "Light Transport I")
   — the single biggest noise win in existence.
4. **ReSTIR + denoising**: read Bitterli et al., "Spatiotemporal Reservoir Resampling" (SIGGRAPH 2020) and the
   SIGGRAPH 2023 course "A Gentle Introduction to ReSTIR", and
   `optixDenoiser` (it's in the SDK you already downloaded).
5. Then DXR in a real engine, and you'll recognize *every single concept*.

You now know the whole stack: thread → ray → intersection → transport →
BVH → silicon. Everything else is content.


---

**Verify it in Python:** `python labs/lab6_rt_core_model.py` — watertight vs Möller–Trumbore on shared edges, tessellated vs analytic spheres, and TLAS/BLAS instancing.
