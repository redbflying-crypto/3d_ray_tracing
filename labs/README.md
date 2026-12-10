# Python labs: measure what the lessons claim

These labs are the "verify" half of each lesson. Every lesson makes claims: counts, rates,
speed-ups, directions of an effect. Each lab re-implements the lesson's algorithm in
NumPy, on the **same scenes with the same arithmetic** as `steps/*.cu`, and checks the
claims with an experiment. Some claims hold up. Some don't. Learning to tell which is the
point.

```powershell
pip install numpy pillow
python labs/run_all.py          # all six labs, ~2 minutes, prints 44 PASS/FAIL checks
python labs/run_all.py 3 5      # only labs 3 and 5
python labs/lab5_bvh.py         # one lab, full narration
```

### Step by step in Jupyter

[`notebooks/`](notebooks/) has one notebook per lab: the same code, split into one section per
experiment, each with a "predict first" prompt before the cell that runs it. Images appear
inline. Set up a virtual environment once, from the repository root:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r labs\requirements.txt
.venv\Scripts\jupyter lab labs\notebooks
```

In VS Code, open a notebook and pick the `.venv` interpreter as its kernel. After editing a lab
script, regenerate its notebook with `python labs/make_notebooks.py`.

- Images are written to `labs/out/`.
- Checks that quote a lesson ("lesson 3 §3.7 says…") refer to the **first edition**, kept in
  `review/original-deepseek/`. The current lessons carry the corrections, so those checks now
  document *why* each correction was made.
- No GPU and no compiler are needed, so you can do the labs before MSVC is installed.

## Why NumPy maps onto CUDA

A NumPy expression over an array of *N* rays does the same computation as a CUDA kernel
over *N* threads: one array element per lane. `rtlab.path_trace()` intersects **all**
live rays, shades **all** hits, compacts the survivors, and repeats. That is the
*wavefront* GPU architecture. The course's kernels are the other design, a *megakernel*
(one thread runs a whole path). Lab 1 and Lab 3 measure the difference.

## The labs

| Lab | Lesson | Experiments | Headline result |
|---|---|---|---|
| [`lab1_gpu_model.py`](lab1_gpu_model.py) | 1. CUDA & the GPU | launch geometry; replay of step 01's kernel; SIMT divergence model; sm_75 occupancy calculator | Step 01's sky renders **upside down**. The launch creates 371,200 threads, not 361,600. |
| [`lab2_ray_sphere.py`](lab2_ray_sphere.py) | 2. Rays & spheres | normal shading + on-screen sphere measurement; float32 cancellation in the quadratic; self-intersection on the r = 1000 ground | Steps 02/03 squash spheres to 0.885 width/height. The half-b root loses up to 44% of the radius at distance. |
| [`lab3_monte_carlo.py`](lab3_monte_carlo.py) | 3. Path tracing | cosine-sampling test; convergence slope; two furnace tests; gamma on a real monitor model; SIMT efficiency from real path lengths | std ∝ N^−½ (variance ∝ N^−1). MAX_BOUNCES = 16 loses **18.5%** of the light at albedo 0.9, and Russian roulette fixes it. No gamma means *darker*, not grey. |
| [`lab4_materials.py`](lab4_materials.py) | 4. Materials & camera | TIR direction; property test of `refract()`; Schlick vs exact Fresnel; energy in a white furnace; render of the capstone scene | TIR happens only when *leaving* glass. Schlick(cos θᵢ) is off by 0.34 inside glass. Fuzzy metal loses 9% of its energy. |
| [`lab5_bvh.py`](lab5_bvh.py) | 5. BVH | the course's median split vs centroid-median vs binned SAH; correctness vs brute force; boxes and spheres per ray; ground-sphere ablation; heat maps | The course's BVH visits **38.5 boxes per ray, not ~7**, so it saves ~10×, not ~30×. SAH: 22×. |
| [`lab6_rt_core_model.py`](lab6_rt_core_model.py) | 6. RT cores & OptiX | Möller–Trumbore vs watertight on shared edges; tessellated vs analytic spheres; TLAS/BLAS instancing | Float32 Möller–Trumbore leaks 1.6% of edge rays; the watertight test leaks 0. Instancing is 151× smaller. |

`rtlab.py` is the shared library: vector math, the course's scenes (an exact replica of the
LCG in step 04), cameras, brute-force intersection, `scatter()`, and the wavefront path
tracer.

## How to work through a lab (students)

1. Read the lesson. **Before running anything**, write down what you expect each experiment
   in the lab's docstring to show.
2. Run the lab. For every `[PASS]` or `[FAIL]`, explain the number in your own words. Where
   a check says the lesson is wrong, find the sentence and rewrite it correctly.
3. Do the exercises below, then port one of your findings back into the CUDA step and
   measure it on the RTX card.

## Exercises

**Lab 1**
- Which 2D block shapes launch zero wasted threads for 800×450 and still keep warps full?
  Then measure on the GPU whether that matters at all.
- Build `05_bvh.cu` with `-Xptxas -v` and place `render<true>`'s register count in the
  occupancy table. Then try `__launch_bounds__(256, 2)`.

**Lab 2**
- Fix steps 02/03 so the spheres are round.
- Port `near_root_stable` to CUDA and render a 0.2-radius sphere 10,000 units away with both
  formulas.

**Lab 3**
- Add an emissive sphere to the step-3 scene and a black sky. Measure the RMSE at 64 spp
  with and without next-event estimation. (You will need a shadow ray and the light's
  solid-angle pdf.)
- Implement Russian roulette in `03_progressive_paths.cu` and reproduce the furnace numbers on
  the GPU.

**Lab 4**
- Make `schlick()` use cos θₜ when `!front_face` and compare the glass hero's rim before and
  after.
- Replace fuzzy metal with GGX (importance-sample the visible normals) and re-run the white
  furnace.

**Lab 5**
- Port the binned SAH builder into `05_bvh.cu`.
- Time median vs SAH on the GPU. Is the GPU speed-up larger or smaller than the test-count
  speed-up of Lab 5.3? Why?
- Implement *ordered* traversal that tests both child boxes and pushes the far one first.
  (Lab 5.3's sign-based near-first barely helps here. Find out why.)

**Lab 6**
- Port the watertight triangle test to CUDA, load an OBJ, and render it with your step-05
  BVH.
- Then render the same mesh with OptiX using `OPTIX_BUILD_INPUT_TYPE_TRIANGLES`, and step 04's
  spheres with `OPTIX_PRIMITIVE_TYPE_SPHERE`.

## Grading suggestion

| Component | Weight |
|---|---|
| Lab write-ups: prediction → measurement → explanation, one page per lab | 40% |
| CUDA ports of three findings, with GPU timings or images | 40% |
| Errata: three course statements you corrected, with evidence | 20% |
