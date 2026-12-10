# Lesson 1 — CUDA and the GPU: why a ray tracer is the perfect GPU program

*Read this, then build `steps/01_first_light.cu`.*

## 1.1 The GPU is not a fast CPU

A CPU core is a scholar: huge caches, branch prediction, out-of-order tricks —
it finishes *one* thread as fast as physics allows. An RTX 2080 Ti has **4352
CUDA cores** organized into **68 SMs (streaming multiprocessors)**, and it wins
by a completely different strategy: **when a thread stalls waiting for memory,
the hardware instantly switches to another thread.** Not "maybe later" —
*instantly, for free*.

So the GPU programming model is:

> Write code for **thousands of threads** that each do a little work, keep them
> all busy, and let the hardware hide memory latency by *oversubscribing*.

A ray tracer is *embarrassingly parallel*: pixel `(x, y)` never touches pixel
`(x+1, y)`. One thread per pixel, no locks, no synchronization. That is why
ray tracing and GPUs found each other, and why your RTX card exists.

## 1.2 The vocabulary: grid → blocks → warps → lanes

```
kernel<<<gridDim, blockDim>>>(args)
```

- You launch a **grid** of **blocks** of **threads**.
- A block is scheduled on one SM and stays there. Max 1024 threads/block
  (typically 256 is a sweet spot).
- The SM executes threads in groups of 32 called a **warp** — *in lockstep*
  (SIMT). If threads of a warp take different branches, **both** branches run, one after the other,
  with the lanes that did not take the current branch masked off (idle). This is **divergence** — remember it, it is
  the #1 ray tracing performance killer (see Lesson 5).
- `__global__` = function that runs on the GPU, callable from host.
- `__device__` = function that runs on the GPU, callable from GPU only.
- `__host__ __device__` = compiles twice — runs on both. All our math
  (vector ops, sphere intersection) is this: host uses it to set up the scene,
  device uses it to render.

Every thread knows its identity from built-ins:

```cuda
int ix = blockIdx.x * blockDim.x + threadIdx.x;  // which column of the image
int iy = blockIdx.y * blockDim.y + threadIdx.y;  // which row
if (ix >= width || iy >= height) return;         // grid may overshoot edges!
```

That `if` is not optional — you launch a whole number of blocks, so your grid
is usually slightly bigger than the image. Threads outside the image must exit.

## 1.3 The anatomy of every CUDA program (memorize this)

```
1. cudaMalloc          — reserve GPU (device) memory
2. cudaMemcpy H2D      — copy scene data host → device
3. kernel<<<...>>>     — launch the GPU code
4. cudaMemcpy D2H      — copy the result image back
5. cudaFree            — release
```

The GPU and CPU have **separate memory** (on your 2080 Ti: 11 GB of GDDR6).
Every byte you render with crosses PCIe at least once — up, and the image back.

## 1.4 Error checking: kernel launches fail *silently*

Kernel launches are **asynchronous** — `cudaMemcpy` D2H is what forces the CPU
to wait. If your kernel crashed, the error surfaces at the *next* CUDA call,
not at the launch. While learning, follow this pattern (used in all steps):

```cuda
render<<<blocks, threads>>>(...);
CUDA_CHECK(cudaGetLastError());      // did the launch itself fail?
CUDA_CHECK(cudaDeviceSynchronize()); // did the kernel run to completion?
```

## 1.5 Memory hierarchy — where a ray tracer puts its data

| Memory | ~Speed (2080 Ti) | Scope | What we store there |
|---|---|---|---|
| Registers | fastest | per-thread | `Ray`, `HitRecord`, loop counters |
| Local | slow (spilled) | per-thread | the BVH traversal *stack* (Lesson 5) |
| Shared | up to 64 KB/SM (Turing) | per-block | (not needed yet — work queues later) |
| L2 | 5.5 MB | all SMs | caches global traffic |
| Global (GDDR6) | ~616 GB/s | everything | framebuffer, spheres, materials |
| Constant | own cache, broadcast | all threads | small read-only scene data |

Two rules of thumb: **if every thread of a warp reads the same value at the same time, it's one
transaction** (broadcast); if threads read scattered values, you pay full memory
latency — which is fine, *as long as you have thousands of threads in flight
to hide it*.

## 1.6 What you're about to render

`steps/01_first_light.cu` draws a 800×450 vertical gradient: sky blue fading to
white. Sounds trivial — it is! — but it exercises the entire pipeline: 2D grid
launch, index math, framebuffer in global memory, D2H copy, and writing a
`PPM` image. Every renderer you ever write is this skeleton plus a fancier
`pixel_color` computation.

The kernel, in full:

```cuda
__global__ void render_gradient(Vec3* fb, int width, int height)
{
    int ix = blockIdx.x * blockDim.x + threadIdx.x;   // column
    int iy = blockIdx.y * blockDim.y + threadIdx.y;   // row
    if (ix >= width || iy >= height) return;

    float u = float(ix) / (width - 1);                // 0..1 left→right
    float v = float(height - 1 - iy) / (height - 1); // 0..1 bottom→top (row 0 = TOP)
    Vec3 top   (0.5f, 0.7f, 1.0f);                    // sky
    Vec3 bottom(1.0f, 1.0f, 1.0f);                    // horizon
    fb[iy * width + ix] = bottom + (top - bottom) * v;
}
```

371,200 threads launched, 360,000 of them inside the image (the rest exit at the
bounds check). The launch: `dim3 threads(16,16); dim3 blocks(50, 29);` —
a 2D grid of 2D blocks mapping straight onto an image. This is the layout
you'll keep for the whole course.

## 1.7 Exercises

1. Change to 8×8 blocks, then 32×8. Does the image change? (No. Does the
   launch overhead?)
2. Add a horizontal component to the gradient: mix *four* corner colors.
3. Launch an illegal configuration (`dim3 threads(64, 32)` = 2048 threads/block) and
   check that `cudaGetLastError()` reports it. Then delete the bounds check, run under
   `compute-sanitizer`, and see which call reports the out-of-bounds write.
4. Time it: wrap the launch in `cudaEventRecord` / `cudaEventElapsedTime`
   (you'll do this for real in Lesson 5).


---

**Verify it in Python:** `python labs/lab1_gpu_model.py` — launch geometry, the upside-down-gradient bug, a SIMT divergence model and an sm_75 occupancy calculator.
