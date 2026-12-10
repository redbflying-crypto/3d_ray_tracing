// ============================================================================
//  STEP 2 — Rays, spheres, and the intersection math
//  Lesson: docs/lesson-2-rays-and-geometry.md
//
//  Build:   nvcc -O3 -arch=sm_75 -o 02_sphere_normal.exe 02_sphere_normal.cu
//  Run:     02_sphere_normal.exe        (writes out02.ppm)
//
//  What you learn: the Ray (P = O + t*D), quadratic sphere intersection,
//  the HitRecord, nearest-hit via a tightening t_max, surface normals, and
//  __constant__ memory for small read-only scene data.
// ============================================================================

#include <cuda_runtime.h>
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
__host__ __device__ inline float dot(const Vec3& a, const Vec3& b)       { return a.x*b.x + a.y*b.y + a.z*b.z; }
__host__ __device__ inline float length_squared(const Vec3& a)           { return dot(a, a); }
__host__ __device__ inline float length(const Vec3& a)                   { return sqrtf(length_squared(a)); }
__host__ __device__ inline Vec3 unit_vector(const Vec3& a)               { return a * (1.0f / length(a)); }

// -------------------------------- the ray ----------------------------------
//   P(t) = origin + t * dir      everything is "solve for t".
struct Ray {
    Point3 origin;
    Vec3   dir;      // NOT normalized — t is then in units of |dir| (fine,
};                   // as long as we always compare t from the same ray).
__host__ __device__ inline Point3 ray_at(const Ray& r, float t) { return r.origin + r.dir * t; }

// ------------------------- the hit record (a POD!) -------------------------
//   Plain data: moves host->device with a raw memcpy. No vtables, ever.
struct HitRecord {
    Point3 p;         // where the hit happened
    Vec3   normal;    // unit surface normal, always facing the incoming ray
    float  t;         // distance along the ray
    bool   front_face;// true if the ray entered the surface
    int    mat;       // material index (used from step 3 on)
};

__host__ __device__ inline void set_face_normal(HitRecord& rec, const Ray& r,
                                                 const Vec3& outward)
{
    rec.front_face = dot(r.dir, outward) < 0.0f;  // entering the surface?
    rec.normal     = rec.front_face ? outward : -outward;
}

// ------------------------------- the scene ---------------------------------
// 4 spheres — small, read-only, read by EVERY thread → __constant__ memory:
//  when all lanes of a warp read the SAME address (they do: every ray loops
//  over sphere i at the same time) the constant cache broadcasts it in one
//  transaction. Lanes reading DIFFERENT addresses would be serialized.
#define MAX_SPHERES 8
struct Sphere { Point3 center; float radius; int mat; };   // material = color idx for now

__constant__ Sphere c_spheres[MAX_SPHERES];
__constant__ int    c_num_spheres = 0;

// ------------------------- sphere intersection -----------------------------
//  Solve |P - C|^2 = r^2 with P = O + tD  →  quadratic in t (see lesson doc
//  for the derivation). Two roots = enter & exit; we want the nearest one
//  INSIDE [t_min, t_max].
__device__ inline bool hit_sphere(const Sphere& s, const Ray& r,
                                  float t_min, float t_max, HitRecord& rec)
{
    Vec3  oc      = r.origin - s.center;
    float a      = length_squared(r.dir);
    float half_b = dot(oc, r.dir);                       // b/2 — saves a divide
    float c      = length_squared(oc) - s.radius * s.radius;
    float disc   = half_b * half_b - a * c;
    if (disc < 0.0f) return false;                       // ray misses sphere
    float sqrtd  = sqrtf(disc);

    float root = (-half_b - sqrtd) / a;                  // near root first
    if (root < t_min || root > t_max) {
        root = (-half_b + sqrtd) / a;                    // try the far root
        if (root < t_min || root > t_max) return false;
    }

    rec.t   = root;
    rec.p   = ray_at(r, root);
    rec.mat = s.mat;
    Vec3 outward = (rec.p - s.center) * (1.0f / s.radius);   // unit by construction
    set_face_normal(rec, r, outward);
    return true;
}

//  Walk all spheres keeping the CLOSEST hit: t_max tightens as we go —
//  later spheres must beat the champion. (Lesson 5 turns this loop into a
//  BVH; Lesson 6 deletes it entirely — same idea, faster search.)
__device__ inline bool hit_scene(const Ray& r, float t_min, float t_max,
                                 HitRecord& rec)
{
    HitRecord tmp;
    bool  hit_any = false;
    float closest = t_max;
    for (int i = 0; i < c_num_spheres; ++i) {
        if (hit_sphere(c_spheres[i], r, t_min, closest, tmp)) {
            hit_any = true;
            closest = tmp.t;
            rec     = tmp;
        }
    }
    return hit_any;
}

// -------------------------------- camera -----------------------------------
//  Simple pinhole: shoot from the origin toward a virtual screen at z = -1.
//  NOTE: we deliberately do NOT write "__constant__ Camera c_camera = {...}" —
//  __constant__/__device__ variables can only be initialized with constant
//  expressions, and our Vec3 constructor call is not one. Instead: declare it
//  empty and upload it with cudaMemcpyToSymbol (see main). That is the
//  standard pattern for any non-trivial data in constant memory.
struct Camera {
    Point3 origin;
    Vec3   lower_left, horizontal, vertical;
    __device__ Ray get_ray(float u, float v) const {
        return Ray{ origin, lower_left + u * horizontal + v * vertical - origin };
    }
};
__constant__ Camera c_camera;   // filled in from the host, below

//  Miss the world → sky gradient. In step 3 this sky becomes a LIGHT SOURCE.
__device__ inline Color3 sky(const Vec3& dir)
{
    float t = 0.5f * (dir.y + 1.0f);
    return Color3(1, 1, 1) + (Color3(0.5f, 0.7f, 1.0f) - Color3(1, 1, 1)) * t;
}

// ------------------------------- the kernel --------------------------------
__global__ void render(Color3* fb, int width, int height)
{
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ix >= width || iy >= height) return;

    float u = (float(ix) + 0.5f) / float(width);               // pixel centre, 0..1 left→right
    float v = (float(height - 1 - iy) + 0.5f) / float(height); // 0..1 BOTTOM→top
    Ray ray = c_camera.get_ray(u, v);

    Color3 color;
    HitRecord rec;
    if (hit_scene(ray, 0.001f, 1e30f, rec)) {
        // "Normal debugging shading": map the normal into RGB.
        // Instantly shows geometry & orientation — every engine has this.
        color = (rec.normal + Vec3(1, 1, 1)) * 0.5f;
    } else {
        color = sky(ray.dir);
    }
    fb[iy * width + ix] = color;
}

// --------------------------------- host ------------------------------------
int main()
{
    const int W = 800, H = 450;
    const size_t N = size_t(W) * size_t(H);

    // Scene: hero sphere on a giant "ground" sphere, plus two sidekicks.
    // Ground: center y=-100.5, r=100 → its top is exactly y=-0.5, so the
    // hero (center y=0, r=0.5) rests ON it. Nice placement math to verify.
    Sphere spheres[MAX_SPHERES] = {
        { {  0.0f,    0.0f, -1.0f }, 0.5f,   0 },   // hero
        { {  0.0f, -100.5f, -1.0f }, 100.0f, 1 },   // ground
        { { -1.15f,   0.0f, -1.4f }, 0.5f,   2 },   // left sidekick
        { {  1.15f,   0.0f, -1.4f }, 0.5f,   3 },   // right sidekick
    };
    int n = 4;

    // cudaMemcpyToSymbol: the __constant__ way of uploading read-only data.
    CUDA_CHECK(cudaMemcpyToSymbol(c_spheres, spheres, n * sizeof(Sphere)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_num_spheres, &n, sizeof(int)));

    // Camera: build it on the host, upload the bits to constant memory.
    Camera cam;
    // The viewport must have the SAME aspect ratio as the image, or every
    // sphere is stretched: 2 units high, 2*W/H units wide (3.56 for 16:9).
    const float aspect = float(W) / float(H);
    cam.origin     = { 0.0f, 0.0f, 0.0f };          // eye at the origin
    cam.lower_left = { -aspect, -1.0f, -1.0f };     // screen at z = -1
    cam.horizontal = { 2.0f * aspect, 0.0f, 0.0f };
    cam.vertical   = { 0.0f, 2.0f, 0.0f };
    CUDA_CHECK(cudaMemcpyToSymbol(c_camera, &cam, sizeof(Camera)));

    Color3* d_fb;
    CUDA_CHECK(cudaMalloc(&d_fb, N * sizeof(Color3)));

    dim3 threads(16, 16);
    dim3 blocks((W + 15) / 16, (H + 15) / 16);
    render<<<blocks, threads>>>(d_fb, W, H);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    Color3* h_fb = (Color3*)malloc(N * sizeof(Color3));
    CUDA_CHECK(cudaMemcpy(h_fb, d_fb, N * sizeof(Color3), cudaMemcpyDeviceToHost));

    FILE* f = fopen("out02.ppm", "wb");
    fprintf(f, "P6\n%d %d\n255\n", W, H);
    for (int i = 0; i < int(N); ++i) {
        unsigned char rgb[3];
        rgb[0] = (unsigned char)(255.99f * h_fb[i].x);
        rgb[1] = (unsigned char)(255.99f * h_fb[i].y);
        rgb[2] = (unsigned char)(255.99f * h_fb[i].z);
        fwrite(rgb, 1, 3, f);
    }
    fclose(f);
    printf("wrote out02.ppm — spheres shaded by their surface normals\n");

    cudaFree(d_fb);
    free(h_fb);
    return 0;
}
