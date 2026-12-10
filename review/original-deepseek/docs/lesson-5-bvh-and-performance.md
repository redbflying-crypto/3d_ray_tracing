# Lesson 5 — Performance and building your own BVH

*Read this, then build `steps/05_bvh.cu` — same image, 10–50× faster.*

## 5.1 How a game developer profiles

Rule zero: **never optimize without measuring.** CUDA gives you nanosecond
timers that don't perturb the GPU:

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
divergence, memory throughput per kernel — the physio of your kernel.
`05_bvh.cu` prints the event timing; leave Nsight for after you believe
the event numbers.

## 5.2 The three killers of GPU ray tracers

1. **Divergence.** A warp (32 threads) executes in lockstep. If 16 rays go
   left in the BVH and 16 go right, *both* sides execute serially at 50%
   efficiency. Ray tracing is *maximum-divergence* code — every ray walks a
   different path. It's why GPUs were "bad at ray tracing" before RT cores,
   and why Ada's **Shader Execution Reordering** (and OptiX's internal
   reordering) exists.
2. **Memory latency.** Every BVH node fetch is a global-memory read the
   ray needs *right now*. Cure: oversubscription — thousands of ready warps
   per SM so someone else computes while yours waits.
3. **Register pressure / spills.** The traversal stack and `HitRecord` live
   in registers; spill to "local" memory and you're back to global-latency
   land. `-Xptxas -v` prints register counts per kernel.

## 5.3 Why O(n) is hopeless and O(log n) is everything

Lesson 4: 800×450 pixels × 200 samples × ~3 bounces × 490 spheres ≈
**10¹¹ intersection tests** for one image. Your 2080 Ti does maybe 10¹⁰
simple float ops/s per SM-fp32 aggregate ~13 TFLOPs... brute force dies on
memory alone, since every sphere of every ray is a scattered global read.

The fix is the same one every engine since Quake's BSP uses: **sort space,
not objects.**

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

For our ~490 spheres with 4-per-leaf: a ray tests ~7 boxes + ~2-3 leaves
≈ 10–20 sphere tests instead of 490. **~30× less work, ~30× less memory
traffic.** (Real engines: SBVH with millions of triangles, 2–3 levels of
instancing — see 5.8.)

### Build (host side, once)

Median split — the simplest decent BVH:

1. Compute the AABB of all spheres in the range.
2. If ≤ 4 spheres → leaf.
3. Else: split along the **longest axis** at the **median** sphere center
   (`std::nth_element` — O(n) partitioning).
4. Recurse both halves.

Nodes land in a flat array (children referenced by index — no pointers:
pointer-chasing across PCIe is death; arrays are `cudaMemcpy`-able):

```cuda
struct BVHNode {
    Vec3 bmin, bmax;         // node AABB
    int  left = -1, right = -1;  // interior children (index into nodes[])
    int  start = -1, count = -1; // leaf: range in spheres[] (reordered!)
};
```

Key trick: after building, **spheres are reordered in memory** so each leaf's
4 spheres are contiguous — leaf loads become 16-byte coalesced-ish reads.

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
corner case: ray exactly on a slab plane — accept the 10⁻⁷ error, or read
branchless-BVH literature in *Ray Tracing Gems* Ch. 3).

**This function, plus a triangle version, is what your RT core runs in
hardware.** You are now one lesson from seeing it.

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
The program prints both timings plus **Mrays/s** (`pixels × samples / time`)
— the renderer's standard flex metric.

Expected on a 2080 Ti at 800×450, 200 spp: brute force in the tens of
seconds; BVH in low single digits. The *image is byte-identical* —
acceleration structures are math-neutral, purely a scheduling of the same
computations. (When they're not, you've built a buggy BVH — the classic
debug is rendering the traversal count as a grayscale heatmap.)

## 5.6 Small things that matter (measure each one!)

- **SoA for hot data.** `Sphere` is 20 bytes with padding — fine here. But
  when arrays get big, Structure-of-Arrays (`float4 cx[]`… or centers and
  radii separately) coalesces better. Try it — measure — keep what wins.
- **`__launch_bounds__(256)`** on the kernel lets the compiler cap registers
  and boost occupancy.
- **Traversal order**: push the child whose box is *nearer* first — more
  early `closest`-pruning. (Nice exercise; measurable.)
- **Leaf size 4 vs 8 vs 16** — the classic BVH tuning knob; different on
  every GPU generation.

## 5.7 What you've really built

A real renderer's skeleton: iterative transport loop (L3) + materials (L4) +
accelerated intersection (L5). Swap sphere for triangle, add textures and
lights, and you'd be at "toy PBRT". Or keep reading — because in 2018
NVIDIA put the *entire* section 5.4 into fixed-function silicon, and it's
sitting in your machine idle right now.

## 5.8 How games do it (preview of L6)

- **Two-level BVH**: per-object BLAS (never rebuilt), one TLAS over instances
  (refit every frame for moving stuff) — exactly how DXR/Vulkan/OptiX
  acceleration structures are structured.
- **Refitting** beats rebuilding for animation; full rebuilds go async.
- Ray reorder + denoise + 1 spp/frame + accumulate: real-time path tracing.

## 5.9 Exercises

1. Heatmap: color each pixel by `nodes_visited` — visualize the tree.
2. Median → **binned SAH** split (surface area heuristic): score splits by
   $cost = SA_{left}·N_{left} + SA_{right}·N_{right}$; ~10-20% faster,
   the standard offline-build heuristic.
3. Add Russian Roulette (L3.9 #3) and re-time at equal quality.
4. Make the glass hero a moving sphere, rebuild the BVH each frame —
  feel the rebuild cost that motivates refit/TLAS in engines.
