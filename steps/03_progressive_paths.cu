// ============================================================================
//  STEP 3 — Monte Carlo path tracing: soft light from a random walk
//  Lesson: docs/lesson-3-path-tracing.md
//
//  Build:   nvcc -O3 -arch=sm_75 -o 03_progressive_paths.exe 03_progressive_paths.cu
//  Run:     03_progressive_paths.exe [samples]      (default 200, writes out03.ppm)
//
//  What you learn: the iterative bounce loop (radiance + throughput — the
//  pattern EVERY GPU renderer uses), per-pixel RNG with cuRAND, cosine-
//  weighted diffuse bounces, anti-aliasing by jittering, progressive
//  accumulation, and gamma correction.
// ============================================================================

#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>

#define CUDA_CHECK(call)                                                     \
    do {                                                                     \
        cudaError_t e = (call);                                              \
        if (e != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA error %s at %s:%d\n",                      \
                    cudaGetErrorString(e), __FILE__, __LINE__);              \
            exit(1);                                                         \
        }                                                                    \
    } while (0)

// ------------------------- small vector library ----------------------------
struct Vec3 {
    float x, y, z;
    __host__ __device__ Vec3() : x(0), y(0), z(0) {}
    __host__ __device__ Vec3(float x, float y, float z) : x(x), y(y), z(z) {}
};
using Point3 = Vec3;
using Color3 = Vec3;

__host__ __device__ inline Vec3 operator+(const Vec3& a, const Vec3& b) { return Vec3(a.x + b.x, a.y + b.y, a.z + b.z); }
__host__ __device__ inline Vec3 operator-(const Vec3& a, const Vec3& b) { return Vec3(a.x - b.x, a.y - b.y, a.z - b.z); }
__host__ __device__ inline Vec3 operator*(const Vec3& a, float s)       { return Vec3(a.x * s, a.y * s, a.z * s); }
__host__ __device__ inline Vec3 operator*(float s, const Vec3& a)       { return a * s; }
__host__ __device__ inline Vec3 operator-(const Vec3& a)                { return Vec3(-a.x, -a.y, -a.z); }
__host__ __device__ inline Vec3& operator+=(Vec3& a, const Vec3& b)     { a.x += b.x; a.y += b.y; a.z += b.z; return a; }
__host__ __device__ inline Vec3& operator*=(Vec3& a, float s)           { a.x *= s; a.y *= s; a.z *= s; return a; }
__host__ __device__ inline float dot(const Vec3& a, const Vec3& b)       { return a.x*b.x + a.y*b.y + a.z*b.z; }
__host__ __device__ inline float length_squared(const Vec3& a)           { return dot(a, a); }
__host__ __device__ inline float length(const Vec3& a)                   { return sqrtf(length_squared(a)); }
__host__ __device__ inline Vec3 unit_vector(const Vec3& a)               { return a * (1.0f / length(a)); }
__host__ __device__ inline Vec3 clamp01(const Vec3& a)
{ return Vec3(fminf(a.x, 1.0f), fminf(a.y, 1.0f), fminf(a.z, 1.0f)); }

struct Ray { Point3 origin; Vec3 dir; };
__host__ __device__ inline Point3 ray_at(const Ray& r, float t) { return r.origin + r.dir * t; }

// ------------------------------- the scene ---------------------------------
// Same skeleton as step 2, now with an albedo (diffuse reflectance color)
// per sphere — the "color" you see is light multiplied on every bounce.
#define MAX_SPHERES 8
#define MAX_BOUNCES 16
struct Sphere { Point3 center; float radius; Color3 albedo; };   // 28 bytes

__constant__ Sphere c_spheres[MAX_SPHERES];
__constant__ int    c_num_spheres = 0;

struct HitRecord { Point3 p; Vec3 normal; float t; bool front_face; int sphere; };

__host__ __device__ inline void set_face_normal(HitRecord& rec, const Ray& r,
                                                const Vec3& outward)
{
    rec.front_face = dot(r.dir, outward) < 0.0f;
    rec.normal     = rec.front_face ? outward : -outward;
}

// Take the sphere's INDEX (not a reference) so the hit record can report
// which sphere was hit — we need its albedo for the next bounce.
__device__ inline bool hit_sphere(int i, const Ray& r,
                                  float t_min, float t_max, HitRecord& rec)
{
    const Sphere& s = c_spheres[i];
    Vec3  oc      = r.origin - s.center;
    float a      = length_squared(r.dir);
    float half_b = dot(oc, r.dir);
    float c      = length_squared(oc) - s.radius * s.radius;
    float disc   = half_b * half_b - a * c;
    if (disc < 0.0f) return false;
    float sqrtd  = sqrtf(disc);

    float root = (-half_b - sqrtd) / a;
    if (root < t_min || root > t_max) {
        root = (-half_b + sqrtd) / a;
        if (root < t_min || root > t_max) return false;
    }
    rec.t      = root;
    rec.p      = ray_at(r, root);
    rec.sphere = i;
    Vec3 outward = (rec.p - s.center) * (1.0f / s.radius);
    set_face_normal(rec, r, outward);
    return true;
}

__device__ inline bool hit_scene(const Ray& r, float t_min, float t_max,
                                 HitRecord& rec)
{
    HitRecord tmp;
    bool  hit_any = false;
    float closest = t_max;
    for (int i = 0; i < c_num_spheres; ++i)
        if (hit_sphere(i, r, t_min, closest, tmp)) {
            hit_any = true;
            closest = tmp.t;
            rec     = tmp;
        }
    return hit_any;
}

// The sky is our LIGHT SOURCE here (an "environment light"). Rays that
// escape the scene pick up its color — that's the only illumination.
__device__ inline Color3 sky(const Vec3& dir)
{
    float t = 0.5f * (dir.y + 1.0f);
    return Color3(1, 1, 1) + (Color3(0.5f, 0.7f, 1.0f) - Color3(1, 1, 1)) * t;
}

// --------------------- GPU randomness: cuRAND, per pixel -------------------
//  rand() is host-only — NEVER in a kernel. Instead: one curandState (XORWOW,
//  48 bytes) per pixel in global memory, initialized ONCE, used forever.
__device__ inline float rnd(curandState* s) { return curand_uniform(s); } // (0,1]

// Uniform random point in the unit ball (rejection sampling — the classic
// from Ray Tracing in One Weekend).
__device__ inline Vec3 random_in_unit_sphere(curandState* s)
{
    while (true) {
        Vec3 p(rnd(s) * 2.0f - 1.0f, rnd(s) * 2.0f - 1.0f, rnd(s) * 2.0f - 1.0f);
        if (length_squared(p) < 1.0f) return p;
    }
}
__device__ inline Vec3 random_unit_vector(curandState* s)
{ return unit_vector(random_in_unit_sphere(s)); }

// -------------------------------- camera -----------------------------------
//  (Uploaded to __constant__ memory from the host via cudaMemcpyToSymbol —
//  see the note in step 02 about constant-expression initializers.)
struct Camera {
    Point3 origin;
    Vec3   lower_left, horizontal, vertical;
    __device__ Ray get_ray(float u, float v) const {
        return Ray{ origin, lower_left + u * horizontal + v * vertical - origin };
    }
};
__constant__ Camera c_camera;   // filled in from the host, below

// --------------------------- the two kernels -------------------------------

// Kernel 1 (run ONCE): give every pixel its own RNG stream.
//   seed=2024, subsequence=pixel index  → statistically independent streams.
__global__ void init_rng(curandState* states, int n)
{
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n) return;
    curand_init(2024u, (unsigned)p, 0, &states[p]);
}

// Kernel 2 (run per SAMPLE): adds ONE path-traced sample per pixel to accum[].
__global__ void render_sample(Color3* accum, curandState* states,
                              int width, int height)
{
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ix >= width || iy >= height) return;
    int p = iy * width + ix;
    curandState* rng = &states[p];

    // Anti-aliasing = sample a random point INSIDE the pixel, not its center.
    // (ix + jitter) / width covers [0,1) exactly; dividing by (width - 1)
    // would overshoot the viewport by one pixel.
    float u = (float(ix) + rnd(rng))              / float(width);    // AA jitter
    float v = (float(height - 1 - iy) + rnd(rng)) / float(height);   // bottom→top
    Ray ray = c_camera.get_ray(u, v);

    // *** THE pattern: iterative path tracing. No recursion on the GPU — ***
    // *** accumulate radiance, attenuate by throughput, move the ray.    ***
    Color3 radiance(0, 0, 0);
    Color3 throughput(1, 1, 1);

    for (int bounce = 0; bounce < MAX_BOUNCES; ++bounce) {
        HitRecord rec;
        // t_min=0.001: skip self-intersection at the bounce point
        // ("shadow acne"). t_max=1e30: "the whole universe".
        if (!hit_scene(ray, 0.001f, 1e30f, rec)) {
            radiance += throughput * sky(ray.dir);   // escaped → sky light
            break;
        }

        // Lambertian diffuse bounce. n + random_unit_vector is EXACTLY
        // cosine-weighted hemisphere sampling (pdf = cos/pi): it cancels the
        // cos/pi of the rendering equation, so a bounce costs throughput *= albedo.
        const Sphere& s = c_spheres[rec.sphere];
        Vec3 dir = rec.normal + random_unit_vector(rng);
        if (length_squared(dir) < 1e-8f) dir = rec.normal;   // grazing degenerate

        ray        = Ray{ rec.p, dir };
        throughput *= s.albedo;      // each bounce multiplies the surviving light
    }

    accum[p] += radiance;   // ONE sample. Average happens when we save.
}

// --------------------------------- host ------------------------------------
int main(int argc, char** argv)
{
    const int W = 800, H = 450;
    const int SAMPLES = argc > 1 ? atoi(argv[1]) : 200;
    const size_t N = size_t(W) * size_t(H);

    Sphere spheres[MAX_SPHERES] = {
        { {  0.0f,    0.0f, -1.0f }, 0.5f,   { 0.7f, 0.3f, 0.3f } },  // hero
        { {  0.0f, -100.5f, -1.0f }, 100.0f, { 0.8f, 0.8f, 0.0f } },  // ground
        { { -1.15f,   0.0f, -1.4f }, 0.5f,   { 0.3f, 0.6f, 0.3f } },  // left
        { {  1.15f,   0.0f, -1.4f }, 0.5f,   { 0.3f, 0.4f, 0.8f } },  // right
    };
    int n = 4;
    CUDA_CHECK(cudaMemcpyToSymbol(c_spheres, spheres, n * sizeof(Sphere)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_num_spheres, &n, sizeof(int)));

    Camera cam;                                // same pinhole as step 02
    const float aspect = float(W) / float(H);  // viewport matches the image
    cam.origin     = { 0.0f, 0.0f, 0.0f };
    cam.lower_left = { -aspect, -1.0f, -1.0f };
    cam.horizontal = { 2.0f * aspect, 0.0f, 0.0f };
    cam.vertical   = { 0.0f, 2.0f, 0.0f };
    CUDA_CHECK(cudaMemcpyToSymbol(c_camera, &cam, sizeof(Camera)));

    Color3*      d_accum;                  // float accumulator — HDR + running mean
    curandState* d_rng;
    CUDA_CHECK(cudaMalloc(&d_accum, N * sizeof(Color3)));
    CUDA_CHECK(cudaMalloc(&d_rng,   N * sizeof(curandState)));
    CUDA_CHECK(cudaMemset(d_accum, 0, N * sizeof(Color3)));

    // RNG init: 1D grid is fine for a linear pass over N pixels.
    {
        int threads = 256;
        int blocks  = int((N + threads - 1) / threads);
        init_rng<<<blocks, threads>>>(d_rng, int(N));
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    dim3 threads(16, 16);
    dim3 blocks((W + 15) / 16, (H + 15) / 16);

    // Progressive rendering: one sample per pixel per launch. Real renderers
    // (and real-time engines!) show you this same convergence, live.
    cudaEvent_t t0, t1;
    cudaEventCreate(&t0);  cudaEventCreate(&t1);
    cudaEventRecord(t0);

    for (int s = 0; s < SAMPLES; ++s) {
        render_sample<<<blocks, threads>>>(d_accum, d_rng, W, H);
        if ((s + 1) % 64 == 0 || s + 1 == SAMPLES) {
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());      // for the progress print
            printf("  %d / %d samples\n", s + 1, SAMPLES);
        }
    }
    cudaEventRecord(t1);
    CUDA_CHECK(cudaEventSynchronize(t1));
    float ms;  CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));

    Color3* h_img = (Color3*)malloc(N * sizeof(Color3));
    CUDA_CHECK(cudaMemcpy(h_img, d_accum, N * sizeof(Color3), cudaMemcpyDeviceToHost));

    FILE* f = fopen("out03.ppm", "wb");
    fprintf(f, "P6\n%d %d\n255\n", W, H);
    for (int i = 0; i < int(N); ++i) {
        // divide by sample count → the Monte Carlo estimate ...
        Color3 c = h_img[i] * (1.0f / float(SAMPLES));
        c = clamp01(c);
        // ... then encode for the display. Monitors apply the sRGB curve
        // (~value^2.2); sqrt (gamma 2) is the RTIOW approximation of its
        // inverse. Skip this and the render is far too DARK (linear 0.5 is
        // shown at ~0.21 brightness); encode twice and it looks washed out.
        Color3 g(sqrtf(c.x), sqrtf(c.y), sqrtf(c.z));
        unsigned char rgb[3];
        rgb[0] = (unsigned char)(255.99f * g.x);
        rgb[1] = (unsigned char)(255.99f * g.y);
        rgb[2] = (unsigned char)(255.99f * g.z);
        fwrite(rgb, 1, 3, f);
    }
    fclose(f);

    printf("wrote out03.ppm  |  %d samples, %dx%d, %d bounces\n", SAMPLES, W, H, MAX_BOUNCES);
    printf("GPU time: %.1f ms  (%.1f Mrays/s primary rays)\n",
           ms, (double(W) * H * SAMPLES) / (ms * 1000.0));

    cudaFree(d_accum);  cudaFree(d_rng);
    free(h_img);
    return 0;
}
