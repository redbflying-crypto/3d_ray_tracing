# Ray Tracing on RTX with CUDA — a hands-on course

You already own the best possible hardware for this: an **NVIDIA GeForce RTX 2080 Ti**
(compute capability **7.5**, sm_75). It was the *first* consumer GPU ever shipped with
dedicated **RT cores**. This course teaches you ray tracing from the silicon up:

1. First you write a **software ray tracer in raw CUDA** — one thread per pixel,
   intersection math you can touch, Monte Carlo light transport you can watch converge.
2. Then you build a **BVH** and make it fast — and discover you just hand-built
   (a simplified version of) exactly what the RT core does in hardware.
3. Finally you meet the **RT core itself** through OptiX, where `optixTrace()` replaces
   your entire intersection loop with one call to fixed-function hardware — while all
   the *shading* stays as CUDA code you wrote yourself.

That last sentence is the whole game-industry secret: RT cores accelerate **"which
triangle did this ray hit?"** — the *physics of light* stays your job.

---

## The five-line mental model

| Ray tracing concept | CUDA implementation | RTX hardware |
|---|---|---|
| One ray per pixel | One CUDA thread per pixel | Same, launched by `__raygen__` |
| "Did the ray hit anything?" | Your `for` loop over spheres / BVH traversal | RT core: box + triangle tests, ~10⁹–10¹⁰ rays/s |
| Bounce! (recursion) | Iterative loop with a `throughput` color | `optixTrace()` call depth (max ~31) |
| Random sampling (Monte Carlo) | `curandState` per pixel, one sample per frame | Same + denoiser (OptiX denoiser, DLSS in games) |
| Accumulate & average | `accum[pixel] += radiance` over frames | Temporal accumulation in every engine |

If you only remember one thing: **a renderer is a function `Color trace(Ray)` —
CUDA runs it two million times in parallel — RT cores make the "hit" test free.**

---

## Course map

| Lesson | Read | Build & run | You will have rendered |
|---|---|---|---|
| 1. CUDA & the GPU execution model | [docs/lesson-1-cuda-and-the-gpu.md](docs/lesson-1-cuda-and-the-gpu.md) | `steps/01_first_light.cu` | a sky gradient |
| 2. Ray math & sphere intersection | [docs/lesson-2-rays-and-geometry.md](docs/lesson-2-rays-and-geometry.md) | `steps/02_sphere_normal.cu` | shaded spheres |
| 3. Monte Carlo path tracing | [docs/lesson-3-path-tracing.md](docs/lesson-3-path-tracing.md) | `steps/03_progressive_paths.cu` | soft-shaded diffuse scene |
| 4. Materials, camera, AA, DOF | [docs/lesson-4-materials-camera.md](docs/lesson-4-materials-camera.md) | `steps/04_full_scene.cu` | the classic ~500-sphere scene |
| 5. Performance + your own BVH | [docs/lesson-5-bvh-and-performance.md](docs/lesson-5-bvh-and-performance.md) | `steps/05_bvh.cu` | same scene, ~10× fewer intersection tests (SAH: ~20×), with timings |
| 6. RT cores & OptiX | [docs/lesson-6-rt-cores-and-optix.md](docs/lesson-6-rt-cores-and-optix.md) | `optix/rtcore_hello.cu` | a hardware-traced triangle |

Every lesson has a **Python lab** in [`labs/`](labs/README.md) that re-implements its algorithm
in NumPy and *measures* its claims (no GPU needed — `python labs/run_all.py`). Read
[`review/REVIEW.md`](review/REVIEW.md) for the errata applied to this edition; the original
files are kept in `review/original-deepseek/`.

The 75-minute undergraduate lecture (23 slides with speaker notes) is in [`lecture/`](lecture/).
[`webapp/`](webapp/) is *Following the Light*, an interactive companion: ten
predict-then-test experiments, the lecture, the course notes, and the Python labs running
in the browser with Pyodide. Serve it with `python -m http.server -d webapp` and open
http://localhost:8000; rebuild its content after editing the course with
`python webapp/build.py`.

Every `.cu` file in `steps/` is **100% self-contained** — one file, one `nvcc` command,
zero dependencies, output is a `.ppm` image (open in IrfanView/GIMP, or convert with
`tools/ppm_to_png.py`).

---

## Setup (this machine: RTX 2080 Ti, CUDA 13.5 ✔)

You already have CUDA 13.5 and a working driver. On Windows, `nvcc` also needs the
**MSVC host compiler**, which is not installed yet. One-time setup (~5 min):

1. Download **Visual Studio 2022 Community** or the lighter
   **"Build Tools for Visual Studio 2022"**
   (https://visualstudio.microsoft.com/downloads/ → "Tools for Visual Studio" tab).
2. In the installer select the **"Desktop development with C++"** workload
   (MSVC v143 + Windows 11/10 SDK). That's all.
3. Compile from the **"x64 Native Tools Command Prompt for VS 2022"** (Start menu —
   it's a cmd window with `cl.exe` and `nvcc` on PATH). Or use the included
   `steps\build_windows.bat`, which works in any shell by calling `vcvars64.bat` for you.

Verify your setup:

```
nvidia-smi                       # shows: NVIDIA GeForce RTX 2080 Ti
nvcc --version                   # shows: release 13.5
cl                               # inside the VS command prompt: Microsoft C/C++ compiler
```

### The `-arch` flag — tell nvcc which GPU generation you own

| GPU | arch flag | notes |
|---|---|---|
| RTX 20xx (you, Turing) | `-arch=sm_75` | first RT cores |
| RTX 30xx (Ampere) | `-arch=sm_86` | 2nd-gen RT |
| RTX 40xx (Ada) | `-arch=sm_89` | 3rd-gen, SER, OMM |
| RTX 50xx (Blackwell) | `-arch=sm_120` | needs CUDA 12.8+ |
| any CUDA 11.6+ toolkit | `-arch=native` | autodetects the installed GPU |

Every command below uses `-arch=sm_75`; swap in your target if you build elsewhere.

### Build & run a step

Windows (from the repo root):

```
cd steps
nvcc -O3 -arch=sm_75 -o 01_first_light.exe 01_first_light.cu
01_first_light.exe
```

Linux/WSL identical minus `.exe`. All steps accept optional args
(`04_full_scene.exe [width] [height] [samples]`) and write `outNN.ppm`.

Convert a `.ppm` to `.png` (needs Python + Pillow):

```
python ..\tools\ppm_to_png.py out04.ppm
```

---

## What RTX actually gives you (the short version)

- **RT core** = fixed-function hardware for (a) ray↔AABB "box" tests during BVH
  traversal and (b) ray↔triangle intersection. On your 2080 Ti this already ran
  billions of tests per second while your SMs are busy shading.
- **Your CUDA shading code stays yours.** OptiX, DXR and Vulkan RT all follow the
  same shape: you write ray-gen / hit / miss *programs*; the hardware walks the
  acceleration structure and calls you back with the hit.
- Real-time path tracing in games (Cyberpunk 2077 RT Overdrive, Alan Wake 2) is:
  1–4 rays/pixel → **resampling** (ReSTIR reuses samples across pixels and frames) →
  **denoising** (NRD, OptiX denoiser, or DLSS Ray Reconstruction) → **upscaling** (DLSS) →
  temporal accumulation. You will build the "1 ray/pixel and accumulate" part
  yourself in Lesson 3 — the exact trick, minus the denoiser.

---

## Reading list (in order)

1. *Ray Tracing in One Weekend* — Shirley — free at https://raytracing.github.io
   (this course is its CUDA translation; the CPU book is a great companion)
2. *Physically Based Rendering: From Theory to Implementation* — https://pbr-book.org
3. NVIDIA OptiX Programming Guide (ships with the free SDK)
4. *Ray Tracing Gems I & II* — free PDFs at https://www.realtimerendering.com/raytracinggems/
5. Peter Shirley et al., *Ray Tracing: The Rest of Your Life* — free at the same site as #1
6. Roger Allen, "Accelerated Ray Tracing in One Weekend in CUDA" (NVIDIA Developer Blog,
   2018) — the CUDA port that steps 01–04 follow
7. Laine, Karras & Aila, "Megakernels Considered Harmful: Wavefront Path Tracing on GPUs" (HPG 2013)

## FAQ

- **Why not start with OptiX/DXR directly?** Because when it's slow or noisy you
  won't know why. After Lesson 5 you *know* what the hardware does — and what it
  can't help you with (materials, sampling, denoising = your CUDA code).
- **Why PPM output instead of a window?** Zero dependencies, total focus on the
  GPU side. Lesson 6's "next steps" covers CUDA↔OpenGL interop for live preview.
- **Can I follow along with CUDA 12.x?** Yes — everything here compiles on CUDA
  11.8+. The OptiX example needs OptiX SDK 7.3+ headers (8.x/9.x recommended), which are free
  downloads; the OptiX runtime itself ships in the NVIDIA driver.
