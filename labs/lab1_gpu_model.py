"""Lab 1 — The GPU execution model, simulated (companion to Lesson 1 / step 01).

You cannot single-step 371,200 threads, but you can *model* them. In this lab
you re-implement the launch arithmetic, a SIMT warp, and the Turing occupancy
rules in NumPy, then use the models to check the course's claims.

Experiments
  1.1  Launch geometry — how many threads does <<<(50,29),(16,16)>>> launch?
  1.2  Index math — replay 01_first_light.cu's kernel bit-for-bit. Which way up
       is the sky?
  1.3  SIMT divergence — a warp runs as long as its slowest lane. Measure the
       lane efficiency of a path-tracing loop, then "reorder" (the idea behind
       Shader Execution Reordering) and measure again.
  1.4  Occupancy — registers per thread vs resident warps on an sm_75 SM.
       Why `__launch_bounds__` and `-Xptxas -v` matter.

Run:  python lab1_gpu_model.py
"""
import numpy as np

from rtlab import banner, check, save_image

# ----------------------------------------------------------------------------
# 1.1 launch geometry
# ----------------------------------------------------------------------------

def launch_stats(W, H, bx=16, by=16):
    gx, gy = -(-W // bx), -(-H // by)          # ceil division, as in the .cu
    launched = gx * gy * bx * by
    active = W * H
    # warps are formed from consecutive linear thread ids inside a block
    # (x fastest, then y): with bx = 16 one warp covers 2 rows of the block.
    tid = np.arange(bx * by)
    lx, ly = tid % bx, tid // bx
    warps_total = gx * gy * (bx * by // 32)
    partial = 0
    idle_warps = 0
    for bxi in range(gx):
        for byi in range(gy):
            ix, iy = bxi * bx + lx, byi * by + ly
            inside = ((ix < W) & (iy < H)).reshape(-1, 32)
            n_in = inside.sum(axis=1)
            partial += np.count_nonzero((n_in > 0) & (n_in < 32))
            idle_warps += np.count_nonzero(n_in == 0)
    return dict(grid=(gx, gy), launched=launched, active=active,
                wasted=launched - active, warps=warps_total,
                partial_warps=partial, empty_warps=idle_warps)


def exp_1_1():
    banner("1.1  Launch geometry of the 800x450 image with 16x16 blocks")
    s = launch_stats(800, 450)
    for k, v in s.items():
        print(f"  {k:14s}: {v}")
    check(s["launched"] == 371_200, "the launch creates 371,200 threads (50 x 29 x 256)")
    check(s["active"] == 360_000, "only 360,000 of them own a pixel")
    print("  The first edition said '361,600 threads' (lesson 1 §1.6) — neither number.")
    print("\n  Exercise: find a block shape with zero wasted threads for 800x450.")
    for bx, by in [(16, 16), (32, 8), (8, 8), (32, 2), (16, 18)]:
        s = launch_stats(800, 450, bx, by)
        print(f"    {bx:2d}x{by:<2d} -> launched {s['launched']:7d}, wasted {s['wasted']:5d}, "
              f"partial warps {s['partial_warps']}")


# ----------------------------------------------------------------------------
# 1.2 replay the step-01 kernel
# ----------------------------------------------------------------------------

def render_gradient(W, H, fixed=False):
    iy, ix = np.mgrid[0:H, 0:W]                  # what blockIdx*blockDim+threadIdx gives
    v = iy / (H - 1)                             # 01_first_light.cu:52  0 at TOP row
    if fixed:
        v = (H - 1 - iy) / (H - 1)               # 0 at BOTTOM row, as in step 02
    top = np.array([0.5, 0.7, 1.0])
    bottom = np.array([1.0, 1.0, 1.0])
    return bottom + (top - bottom) * v[..., None]


def exp_1_2():
    banner("1.2  Replay 01_first_light.cu — which way up is the sky?")
    img = render_gradient(800, 450)
    top_row, bottom_row = img[0].mean(axis=0), img[-1].mean(axis=0)
    print(f"  top row colour    = {top_row.round(2)}   (PPM row 0 is the TOP of the picture)")
    print(f"  bottom row colour = {bottom_row.round(2)}")
    check(np.allclose(top_row, [1, 1, 1]),
          "BUG reproduced: the first edition's kernel is white at the top, blue at the bottom")
    print("  Its comment said 'white at the horizon, blue up top', but v ran 0 -> 1 from")
    print("  the top row down, so the gradient was upside down (fixed in this edition).")
    fixed = render_gradient(800, 450, fixed=True)
    check(np.allclose(fixed[0].mean(axis=0), [0.5, 0.7, 1.0]),
          "fixed kernel (v = (H-1-iy)/(H-1)) puts the blue at the top")
    save_image("lab1_gradient_course", img, transfer=None)
    save_image("lab1_gradient_fixed", fixed, transfer=None)


# ----------------------------------------------------------------------------
# 1.3 SIMT divergence
# ----------------------------------------------------------------------------

def warp_efficiency(work_per_lane, warp=32):
    """A warp executes until its slowest lane finishes (others are masked).
    Efficiency = useful lane-iterations / issued lane-iterations."""
    w = np.asarray(work_per_lane, float)
    pad = (-len(w)) % warp
    w = np.concatenate([w, np.zeros(pad)]).reshape(-1, warp)
    issued = w.max(axis=1).sum() * warp
    return w.sum() / issued


def wavefront_efficiency(lengths, warp=32):
    """Wavefront model: after every bounce the surviving rays are compacted
    into full warps, so only the last warp of each bounce is partly empty."""
    lengths = np.asarray(lengths)
    useful = issued = 0
    for b in range(1, lengths.max() + 1):
        n_active = np.count_nonzero(lengths >= b)
        useful += n_active
        issued += -(-n_active // warp) * warp
    return useful / issued


def exp_1_3(rng):
    banner("1.3  SIMT divergence: a warp is as slow as its longest path")
    # Path lengths in a diffuse scene are roughly geometric: each bounce the
    # path escapes to the sky with probability p_escape. (Lab 3 measures the
    # real distribution; this is the toy model.)
    n = 32 * 20_000
    for p_escape in (0.7, 0.4, 0.15):
        lengths = np.minimum(rng.geometric(p_escape, n), 16)
        eff = warp_efficiency(lengths)
        eff_wave = wavefront_efficiency(lengths)
        print(f"  P(escape)={p_escape:4.2f}: mean path {lengths.mean():5.2f} bounces | "
              f"megakernel SIMT efficiency {eff:5.1%} | wavefront (compact each bounce) {eff_wave:5.1%}")
    print("""
  Read-out: in the course's "megakernel" (one thread runs a whole path), most
  lanes of a warp sit idle waiting for the warp's longest path. Re-packing
  the surviving rays into full warps between bounces recovers almost all of
  it: that is the wavefront architecture (Laine et al., HPG 2013), and
  `path_trace()` in rtlab.py works this way. Shader Execution Reordering
  (SER, Ada and later) re-groups threads by coherence hints in hardware
  for the same reason. The price is memory traffic for the ray queues.

  Correction to lesson 1 §1.2: a divergent branch does not leave "half the
  lanes" idle — it leaves the *non-taking* lanes idle, which can be 1 or 31.""")
    # the 2-way branch model of lesson 5 §5.2
    lanes_left = rng.random((100_000, 32)) < 0.5
    both = np.mean(lanes_left.any(axis=1) & (~lanes_left).any(axis=1))
    check(both > 0.99, f"with random left/right decisions, {both:.1%} of warps execute BOTH sides")


# ----------------------------------------------------------------------------
# 1.4 occupancy on Turing (compute capability 7.5)
# ----------------------------------------------------------------------------
SM75 = dict(max_warps=32, max_blocks=16, regs=65536, reg_alloc_unit=256,
            max_regs_per_thread=255, smem=65536)


def occupancy(regs_per_thread, block=256, smem_per_block=0, sm=SM75):
    warps_per_block = -(-block // 32)
    regs_per_warp = -(-regs_per_thread * 32 // sm["reg_alloc_unit"]) * sm["reg_alloc_unit"]
    by_regs = (sm["regs"] // regs_per_warp) // warps_per_block
    by_warps = sm["max_warps"] // warps_per_block
    by_smem = sm["smem"] // smem_per_block if smem_per_block else 10 ** 9
    blocks = min(by_regs, by_warps, sm["max_blocks"], by_smem)
    return blocks * warps_per_block / sm["max_warps"], blocks


def exp_1_4():
    banner("1.4  Occupancy vs registers on an sm_75 SM (RTX 2080 Ti)")
    print("  regs/thread | resident blocks of 256 | warps/SM | occupancy")
    for r in (32, 48, 64, 72, 80, 96, 128, 168, 255):
        occ, blocks = occupancy(r)
        print(f"  {r:11d} | {blocks:22d} | {blocks * 8:8d} | {occ:6.0%}")
    check(occupancy(64)[0] == 1.0, "<= 64 registers/thread keeps all 32 warps resident")
    check(occupancy(72)[0] == 0.75, "72 registers -> 3 blocks of 256 -> 75% occupancy")
    check(occupancy(96)[0] == 0.5, "96 registers halves occupancy with 256-thread blocks")
    print("""
  Read-out: Turing holds at most 32 warps (1024 threads) per SM. A path-tracing
  kernel with a BVH stack typically needs 64-128 registers; crossing 64 costs a
  quarter of the resident warps, crossing 80 costs half — fewer warps to hide
  memory latency with. Build with
      nvcc -O3 -arch=sm_75 -Xptxas -v 05_bvh.cu
  to see the real register count of `render<true>` and place it in this table.
  `__launch_bounds__(256, 2)` asks the compiler to fit 2 blocks/SM (<= 128
  regs); it may spill to local memory instead — measure both.""")


def main():
    rng = np.random.default_rng(1)
    exp_1_1()
    exp_1_2()
    exp_1_3(rng)
    exp_1_4()


if __name__ == "__main__":
    main()
