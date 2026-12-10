# Linux / WSL build for the CUDA ray tracing course.
#   make          — build all five steps
#   make run04    — build + run step 04 at 200 samples
# Make sure nvcc is on PATH (e.g. /usr/local/cuda/bin).

ARCH ?= sm_75       # RTX 20xx. RTX 30xx: sm_86, 40xx: sm_89, 50xx: sm_120
NVCC  ?= nvcc
FLAGS  = -O3 -arch=$(ARCH)

all: 01 02 03 04 05

01: 01_first_light.cu
	$(NVCC) $(FLAGS) -o 01_first_light 01_first_light.cu

02: 02_sphere_normal.cu
	$(NVCC) $(FLAGS) -o 02_sphere_normal 02_sphere_normal.cu

03: 03_progressive_paths.cu
	$(NVCC) $(FLAGS) -o 03_progressive_paths 03_progressive_paths.cu

04: 04_full_scene.cu
	$(NVCC) $(FLAGS) -o 04_full_scene 04_full_scene.cu

05: 05_bvh.cu
	$(NVCC) $(FLAGS) -o 05_bvh 05_bvh.cu

run01: 01
	./01_first_light
run02: 02
	./02_sphere_normal
run03: 03
	./03_progressive_paths 512
run04: 04
	./04_full_scene 800 450 200
run05: 05
	./05_bvh 800 450 100

clean:
	rm -f 01_first_light 02_sphere_normal 03_progressive_paths 04_full_scene 05_bvh out*.ppm

.PHONY: all clean run01 run02 run03 run04 run05
