// ============================================================================
//  STEP 1 — First light: your first CUDA kernel, one thread per pixel
//  Lesson: docs/lesson-1-cuda-and-the-gpu.md
//
//  Build:   nvcc -O3 -arch=sm_75 -o 01_first_light.exe 01_first_light.cu
//  Run:     01_first_light.exe          (writes out01.ppm)
//  View:    open out01.ppm in IrfanView/GIMP, or:
//           python ..\tools\ppm_to_png.py out01.ppm
//
//  What you learn: grid/block/thread indexing, a 2D launch shaped like an
//  image, device memory (cudaMalloc), D2H copy, and writing a PPM image.
//  This skeleton survives into every renderer you will ever write.
// ============================================================================

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

// ---------------------------------------------------------------------------
// A 3-component float vector. Marked __host__ __device__ so the SAME code
// compiles for CPU and GPU — we use it in main() and in kernels.
// (For real projects use CUDA's built-in float3 + operators, or GLM.)
// ---------------------------------------------------------------------------
struct Vec3 {
    float x, y, z;
    __host__ __device__ Vec3() : x(0), y(0), z(0) {}
    __host__ __device__ Vec3(float x, float y, float z) : x(x), y(y), z(z) {}
};
__host__ __device__ inline Vec3 operator+(const Vec3& a, const Vec3& b) { return Vec3(a.x + b.x, a.y + b.y, a.z + b.z); }
__host__ __device__ inline Vec3 operator-(const Vec3& a, const Vec3& b) { return Vec3(a.x - b.x, a.y - b.y, a.z - b.z); }
__host__ __device__ inline Vec3 operator*(const Vec3& a, float s)       { return Vec3(a.x * s, a.y * s, a.z * s); }

// ---------------------------------------------------------------------------
// THE KERNEL. Runs once per thread; we launch one thread per pixel.
//
//   threadIdx.x + blockIdx.x * blockDim.x  →  pixel column
//   threadIdx.y + blockIdx.y * blockDim.y  →  pixel row
//
// An 800x450 image with 16x16 blocks launches a 50x29 grid = 371,200
// threads; 360,000 of them own a pixel, the other 11,200 exit at the bounds
// check below. The GPU eats this for breakfast — the launch takes microseconds.
// ---------------------------------------------------------------------------
__global__ void render_gradient(Vec3* framebuffer, int width, int height)
{
    int ix = blockIdx.x * blockDim.x + threadIdx.x;   // column (0..width-1)
    int iy = blockIdx.y * blockDim.y + threadIdx.y;   // row    (0..height-1)

    // The grid is rounded up to whole blocks — it may overshoot the image.
    // Threads outside the image must leave immediately (they'd write OOB).
    if (ix >= width || iy >= height) return;

    float u = float(ix) / float(width  - 1);          // 0..1, left → right
    // Row 0 is the TOP of the image (PPM rows go top-down), so v must run
    // from 1 at the top to 0 at the bottom for "blue up top".
    float v = float(height - 1 - iy) / float(height - 1);  // 0..1, bottom → top

    // A vertical sky gradient: white at the horizon, blue up top.
    Vec3 top   (0.5f, 0.7f, 1.0f);
    Vec3 bottom(1.0f, 1.0f, 1.0f);
    Vec3 color = bottom + (top - bottom) * v;

    // Row-major layout: pixel (ix, iy) lives at iy*width + ix.
    framebuffer[iy * width + ix] = color;
}

int main()
{
    const int W = 800, H = 450;
    const size_t N = size_t(W) * size_t(H);

    // --- 1) Device memory for the output image -----------------------------
    Vec3* d_fb = nullptr;
    if (cudaMalloc(&d_fb, N * sizeof(Vec3)) != cudaSuccess) {
        fprintf(stderr, "cudaMalloc failed — is there a GPU in this machine?\n");
        return 1;
    }

    // --- 2) Launch: 16x16 threads per block, enough blocks to cover -------
    // A 2D grid of 2D blocks maps straight onto a 2D image. 256 threads/block
    // is the classic sweet spot (up to 1024 is allowed).
    dim3 threads(16, 16);
    dim3 blocks((W + threads.x - 1) / threads.x,   // ceil division per axis
                (H + threads.y - 1) / threads.y);
    render_gradient<<<blocks, threads>>>(d_fb, W, H);

    // Kernel launches are ASYNC and fail silently — always check like this
    // while learning. (Later you'll wrap these in a CUDA_CHECK macro.)
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "launch failed: %s\n", cudaGetErrorString(err));
        return 1;
    }
    cudaDeviceSynchronize();   // wait for the GPU to actually finish

    // --- 3) Copy the image back to host memory -----------------------------
    Vec3* h_fb = (Vec3*)malloc(N * sizeof(Vec3));
    cudaMemcpy(h_fb, d_fb, N * sizeof(Vec3), cudaMemcpyDeviceToHost);

    // --- 4) Write a PPM (the simplest real image format on Earth) ----------
    FILE* f = fopen("out01.ppm", "wb");
    if (!f) { fprintf(stderr, "cannot open out01.ppm\n"); return 1; }
    fprintf(f, "P6\n%d %d\n255\n", W, H);      // header: binary RGB, 8-bit
    for (int i = 0; i < int(N); ++i) {
        unsigned char rgb[3];
        rgb[0] = (unsigned char)(255.99f * h_fb[i].x);   // 0..1 float → 0..255
        rgb[1] = (unsigned char)(255.99f * h_fb[i].y);
        rgb[2] = (unsigned char)(255.99f * h_fb[i].z);
        fwrite(rgb, 1, 3, f);
    }
    fclose(f);

    printf("wrote out01.ppm (%d x %d, %zu pixels, %u threads launched)\n",
           W, H, N, blocks.x * blocks.y * threads.x * threads.y);

    // --- 5) Clean up --------------------------------------------------------
    cudaFree(d_fb);
    free(h_fb);
    return 0;
}
