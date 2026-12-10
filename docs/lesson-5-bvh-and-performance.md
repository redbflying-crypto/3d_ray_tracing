# Lesson 5 — Performance and building your own BVH

*Read this, then build `steps/05_bvh.cu` — same image, far fewer intersection tests. How many fewer? Measure.*

## 5.1 How a game developer profiles

Rule zero: **never optimize without measuring.** CUDA events time GPU work (≈0.5 µs resolution) without stalling it:

```cuda
cudaEvent_t start, stop;
cudaEventCreate(&start);  cudaEventCreate(&stop);
cudaEventRecord(start);
render<<<...>>>(...);                    // the work
cudaEventRecord(stop);
cudaEventSynchronize(stop);
float ms;  cudaEventElapsedTime(&ms, start, stop);
```

For deep dives use **Nsight Compute** (`ncu`): it reports occupancy,
divergence, memory throughput per kernel — the vital signs of your kernel.
`05_bvh.cu` prints the event timing; leave Nsight for after you believe
the event numbers.

## 5.2 The three killers of GPU ray tracers

1. **Divergence.** A warp (32 threads) executes in lockstep. If 16 rays go
   left in the BVH and 16 go right, *both* sides execute serially at 50%
   efficiency. Ray tracing is *maximum-divergence* code — every ray walks a
   different path. It's why GPUs were "bad at ray tracing" before RT cores,
   and why Ada's **Shader Execution Reordering** (an explicit reorder call in OptiX, DXR and
Vulkan) exists. The software cure is the *wavefront* design — compact the surviving rays
into full warps between bounces (Laine, Karras & Aila 2013). Lab 1.3 and Lab 3.5 measure
this course's one-thread-per-path loop at ~29% lane efficiency.
2. **Memory latency.** Every BVH node fetch is a global-memory read the
   ray needs *right now*. Cure: oversubscription — thousands of ready warps
   per SM so someone else computes while yours waits.
3. **Register pressure / spills.** The traversal stack and `HitRecord` live
   in registers; spill to "local" memory and you're back to global-latency
   land. `-Xptxas -v` prints register counts per kernel.

## 5.3 Why O(n) is hopeless and O(log n) is everything

Lesson 4: 800×450 pixels × 200 samples × ~2.7 segments × 477 spheres ≈ **10¹¹ ray–sphere
tests** for one image. At ~13 FP32 TFLOP/s and ~30 flops per test that is ≥ 0.25 s of pure
arithmetic even if nothing else got in the way. Note *what kind* of cost it is: brute force
is **compute-bound** — all 32 lanes of a warp read the *same* sphere `i` at the same time, a
cache-resident broadcast. The problem is O(n) work per ray, not memory.

The fix: organize the scene hierarchically so one test can reject a whole group. BSP and
k-d trees (Quake's BSP among them) partition **space**; a BVH partitions **objects** into
nested boxes, which may overlap. GPUs and RT cores use BVHs.

## 5.4 The BVH (Bounding Volume Hierarchy)

A binary tree over geometry. Each node stores an **axis-aligned box (AABB)**
containing *everything beneath it*; leaves store small batches of spheres.
Traversal: test ray vs box (cheap!) — miss → skip the entire subtree.

```
        [root AABB: whole world]
        /                      \
   [left half]              [right half]
   /        \                  ...
 [leaf: spheres 0..3]  [leaf: spheres 4..7] ...
```

For our 477 spheres with 4 per leaf, a naive estimate says ~7 boxes + 2–3 leaves per ray.
**Measured** on this scene with the median split below (Lab 5.3): **38.5 boxes + 10 spheres
per camera ray — about 10× fewer tests than brute force, not 30×.** The reason is in the
box after the build. (Real engines: SBVH with millions of triangles, 2–3 levels of
instancing — see 5.8.)

### Build (host side, once)

Median split — the simplest decent BVH:

1. Compute the AABB of all spheres in the range.
2. If ≤ 4 spheres → leaf.
3. Else: split along the **longest axis** at the **median** sphere center
   (`std::nth_element` — O(n) partitioning).
4. Recurse both halves.

Nodes land in a flat array (children referenced by index — no pointers:
host pointers are meaningless on the device, while indices survive a `cudaMemcpy`):

```cuda
struct BVHNode {
    Vec3 bmin, bmax;         // node AABB
    int  left = -1, right = -1;  // interior children (index into nodes[])
    int  start = -1, count = -1; // leaf: range in spheres[] (reordered!)
};
```

Key trick: after building, **spheres are reordered in memory** so each leaf's
4 spheres are contiguous — a leaf's spheres sit in one or two cache lines.

> **Why the median split struggles on this scene (Lab 5.1).** The root box is ~2000 units
> tall because of the r = 1000 ground sphere, so the "longest axis" is **Y** — but 473 of
> the 477 centres sit at y = 0.2. `nth_element` splits a pile of ties: each child gets an
> arbitrary half of the field, and the ground ends up 7 levels deep. A **binned SAH** split
> (exercise 2) isolates the ground at depth 1 and cuts the work to ~22× below brute force;
> so does keeping the ground out of the BVH, as a plane (Lab 5.4). One outlier primitive
> can wreck an object-median BVH — check your trees, don't assume them.

### Traverse (device side, stack, NO recursion)

```cuda
__device__ bool hit_bvh(const Ray& r, float t_min, float t_max, ...) {
    int stack[32];  int sp = 0;              // local-memory stack
    stack[sp++] = 0;                          // root
    float closest = t_max;
    Vec3 inv = Vec3(1.0f/r.dir.x, 1.0f/r.dir.y, 1.0f/r.dir.z);  // precompute!
    while (sp > 0) {
        const BVHNode& n = nodes[stack[--sp]];
        if (!hit_aabb(n.bmin, n.bmax, r.origin, inv, t_min, closest)) continue;
        if (n.count >= 0) {                   // leaf: test the spheres
            for (int i = n.start; i < n.start + n.count; ++i)
                if (hit_sphere(spheres[i], r, t_min, closest, tmp)) {
                    closest = tmp.t; rec = tmp; hit_any = true;
                }
        } else { stack[sp++] = n.left; stack[sp++] = n.right; }
    }
    return hit_any;
}
```

### The slab test — ray vs AABB in 6 multiply-adds

For each axis: where does the ray enter/exit the slab? Intersect the three
per-axis intervals; overlap ⇒ hit. With the **precomputed inverse direction**
there's not a single division in the loop:

```cuda
__device__ bool hit_aabb(const Vec3& bmin, const Vec3& bmax,
                         const Vec3& org, const Vec3& inv, float t0, float t1) {
    float a0 = (bmin.x - org.x) * inv.x,  a1 = (bmax.x - org.x) * inv.x;
    t0 = fmaxf(t0, fminf(a0, a1));   t1 = fminf(t1, fmaxf(a0, a1));
    float b0 = (bmin.y - org.y) * inv.y,  b1 = (bmax.y - org.y) * inv.y;
    t0 = fmaxf(t0, fminf(b0, b1));   t1 = fminf(t1, fmaxf(b0, b1));
    float c0 = (bmin.z - org.z) * inv.z,  c1 = (bmax.z - org.z) * inv.z;
    t0 = fmaxf(t0, fminf(c0, c1));   t1 = fminf(t1, fmaxf(c0, c1));
    return t1 > t0;                  // interval survived ⇒ box hit
}
```

This is branchless and inf/NaN-tolerant enough in practice (the classic
corner case: ray exactly on a slab plane — accept the 10⁻⁷ error, or see Majercik et al., JCGT 2018, and *Ray Tracing Gems II*, ch. 2).

**Box tests like this one, a watertight triangle test, and the traversal loop itself are
what your RT core runs in hardware** (NVIDIA has not published its exact arithmetic). You are now one lesson from seeing it.

## 5.5 Template specialization — two renderers, one source

`05_bvh.cu` compiles the kernel twice via a template parameter:

```cuda
template <bool UseBVH>
__global__ void render(...);
...
render<true><<<...>>>(...);    // BVH version → image + timing
render<false><<<...>>>(...);   // brute force → timing only
```

Compile-time branching = zero runtime cost, and the comparison is honest.
The program prints both timings plus **M primary rays/s** (`pixels × samples / time` —
camera samples; each traces ~2.7 segments in this scene, so count segments before you
compare with "gigarays" marketing figures).

On your 2080 Ti at 800×450, 200 spp: **predict first** (Lab 5.3's test-count model says
~10×), then measure. Expect the measured speed-up to be *lower* than the test-count ratio —
BVH traversal diverges and reads scattered memory, brute force does neither. The image is
identical (up to ties between equally distant hits) —
acceleration structures are math-neutral, purely a scheduling of the same
computations. (When they're not, you've built a buggy BVH — the classic
debug is rendering the traversal count as a grayscale heatmap.)

## 5.6 Small things that matter (measure each one!)

- **SoA for hot data.** `Sphere` is 20 bytes — no padding, but not 16-byte aligned, so no vectorized `float4` loads. But
  when arrays get big, Structure-of-Arrays (`float4 cx[]`… or centers and
  radii separately) coalesces better. Try it — measure — keep what wins.
- **`__launch_bounds__(256)`** on the kernel lets the compiler cap registers
  and boost occupancy.
- **Traversal order**: push the child whose box is *nearer* first — more early `closest`-pruning. (Measurable — and Lab 5.3 finds a direction-sign order gives
almost nothing on this scene. Work out why.)
- **Leaf size 4 vs 8 vs 16** — the classic BVH tuning knob; different on
  every GPU generation.

## 5.7 What you've really built

A real renderer's skeleton: iterative transport loop (L3) + materials (L4) +
accelerated intersection (L5). Swap sphere for triangle, add textures and
lights, and you'd be at "toy PBRT". Or keep reading — because in 2018
NVIDIA put the *entire* section 5.4 into fixed-function silicon, and it's
sitting in your machine idle right now.

## 5.8 How games do it (preview of L6)

- **Two-level BVH**: per-object BLAS (built once for rigid meshes; **refit or rebuilt every
  frame** for skinned or deforming ones), one TLAS over instances (usually **rebuilt** every
  frame — it is small) — exactly how DXR/Vulkan/OptiX
  acceleration structures are structured.
- **Refitting** is cheaper than rebuilding but degrades tree quality as geometry moves;
  engines refit most frames and rebuild periodically or asynchronously.
- Ray reorder + denoise + 1 spp/frame + accumulate: real-time path tracing.

## 5.9 Exercises

1. Heatmap: color each pixel by `nodes_visited` — visualize the tree.
2. Median → **binned SAH** split (surface area heuristic): score splits by
   $cost = SA_{left}·N_{left} + SA_{right}·N_{right}$; the standard build heuristic. On *this* scene it halves the work (Lab 5.3) because it
fixes the ground-sphere problem; on well-behaved scenes expect 10–30%.
3. Add Russian Roulette (L3.9 #3) and re-time at equal quality.
4. Make the glass hero a moving sphere, rebuild the BVH each frame —
  feel the rebuild cost that motivates refit/TLAS in engines.


---

**Verify it in Python:** `python labs/lab5_bvh.py` — the course's median split vs centroid-median vs binned SAH, correctness against brute force, boxes and spheres per ray, and heat maps.
