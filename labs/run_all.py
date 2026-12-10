"""Run every lab and print a PASS/FAIL summary.   python run_all.py [lab numbers]

Each [PASS] line is a measured fact about the course: either a claim that
holds, or (where the message says so) a claim that the lab shows to be wrong.
"""
import importlib
import sys
import time

import rtlab

LABS = {
    1: "lab1_gpu_model",
    2: "lab2_ray_sphere",
    3: "lab3_monte_carlo",
    4: "lab4_materials",
    5: "lab5_bvh",
    6: "lab6_rt_core_model",
}

if __name__ == "__main__":
    wanted = [int(a) for a in sys.argv[1:]] or list(LABS)
    t0 = time.perf_counter()
    for k in wanted:
        importlib.import_module(LABS[k]).main()
    ok = sum(r for r, _ in rtlab.RESULTS)
    print(f"\n{ok}/{len(rtlab.RESULTS)} checks passed in {time.perf_counter() - t0:.0f} s")
    for r, msg in rtlab.RESULTS:
        if not r:
            print(f"  FAILED: {msg}")
    sys.exit(0 if ok == len(rtlab.RESULTS) else 1)
