// ============================================================================
//  STEP 4 — The full monty: materials, camera, bokeh, ~500 spheres
//  Lesson: docs/lesson-4-materials-camera.md
//
//  Build:   nvcc -O3 -arch=sm_75 -o 04_full_scene.exe 04_full_scene.cu
//  Run:     04_full_scene.exe [width] [height] [samples]
//           defaults: 800 450 100          (writes out04.ppm)
//
//  What you learn: a material system as tagged PODs (no vtables on GPU!),
//  Lambertian / metal / dielectric scattering, a look-at camera with field
//  of view and depth of field, and a 490-sphere scene generated on the host.
//  This is the complete "Ray Tracing in One Weekend" image, in CUDA.
//
//  Brute force: every ray tests every sphere (O(n)). On a 2080 Ti at the
//  default settings expect ~a minute. STEP 5's median-split BVH cuts the
//  work ~10x on this scene (SAH ~20x) — measure it, don't trust the claim.
// ============================================================================

#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>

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
__host__ __device__ inline Vec3 cross(const Vec3& a, const Vec3& b)
{ return Vec3(a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x); }
__host__ __device__ inline float length_squared(const Vec3& a)           { return dot(a, a); }
__host__ __device__ inline float length(const Vec3& a)                   { return sqrtf(length_squared(a)); }
__host__ __device__ inline Vec3 unit_vector(const Vec3& a)               { return a * (1.0f / length(a)); }
__host__ __device__ inline Vec3 clamp01(const Vec3& a)
{ return Vec3(fminf(a.x, 1.0f), fminf(a.y, 1.0f), fminf(a.z, 1.0f)); }

struct Ray { Point3 origin; Vec3 dir; };
__host__ __device__ inline Point3 ray_at(const Ray& r, float t) { return r.origin + r.dir * t; }

// --------------------- materials: tagged POD, no vtables -------------------
//  A virtual scatter() would mean non-POD data + indirect calls + divergent
//  warps. The CUDA way: one enum tag + a switch. Real engines do the same.
enum MatType { MAT_LAMBERTIAN, MAT_METAL, MAT_DIELECTRIC };

struct Material {
    MatType type;
    Color3  albedo;
    float   fuzz;      // metal: roughness 0..1
    float   ior;       // dielectric: refractive index (glass = 1.5)
};

//  Geometry is separate from materials — objects reference materials by
//  index, thousands share one. That's the instancing pattern real engines
//  (and OptiX acceleration structures) use.
struct Sphere {
    Point3 center;
    float  radius;
    int    mat;
};

struct HitRecord {
    Point3 p;
    Vec3   normal;
    float  t;
    bool   front_face;
    int    mat;
};

__host__ __device__ inline void set_face_normal(HitRecord& rec, const Ray& r,
                                                const Vec3& outward)
{
    rec.front_face = dot(r.dir, outward) < 0.0f;
    rec.normal     = rec.front_face ? outward : -outward;
}

// ----------------------------- GPU randomness ------------------------------
__device__ inline float rnd(curandState* s) { return curand_uniform(s); }

__device__ inline Vec3 random_in_unit_sphere(curandState* s)
{
    while (true) {
        Vec3 p(rnd(s) * 2.0f - 1.0f, rnd(s) * 2.0f - 1.0f, rnd(s) * 2.0f - 1.0f);
        if (length_squared(p) < 1.0f) return p;
    }
}
__device__ inline Vec3 random_unit_vector(curandState* s)
{ return unit_vector(random_in_unit_sphere(s)); }

__device__ inline Vec3 random_in_unit_disk(curandState* s)
{
    while (true) {
        Vec3 p(rnd(s) * 2.0f - 1.0f, rnd(s) * 2.0f - 1.0f, 0.0f);
        if (length_squared(p) < 1.0f) return p;
    }
}

// ------------------------------ optics laws --------------------------------
//  Reflection:  R = V - 2(V.n)n        ("angle in = angle out")
__host__ __device__ inline Vec3 reflect(const Vec3& v, const Vec3& n)
{ return v - 2.0f * dot(v, n) * n; }

//  Refraction (Snell): split the bent ray into its perpendicular and
//  parallel-to-normal components and rescale. Full derivation in the lesson.
__host__ __device__ inline Vec3 refract(const Vec3& uv, const Vec3& n,
                                        float etai_over_etat)
{
    float cos_theta   = fminf(dot(-uv, n), 1.0f);
    Vec3  r_out_perp  =  (uv + n * cos_theta) * etai_over_etat;
    Vec3  r_out_parll =  n * (-sqrtf(fabsf(1.0f - length_squared(r_out_perp))));
    return r_out_perp + r_out_parll;
}

//  Schlick's polynomial approximation of Fresnel reflectance.
__host__ __device__ inline float schlick(float cosine, float ratio)
{
    float r0 = (1.0f - ratio) / (1.0f + ratio);
    r0 = r0 * r0;
    return r0 + (1.0f - r0) * powf(1.0f - cosine, 5.0f);
}

// --------------------------- material scattering ---------------------------
//  "A ray hit surface m — what happens?" Answers with an attenuation color,
//  a scattered ray, or false = the ray is absorbed (path dies).
__device__ inline bool scatter(const Material& m, const Ray& r_in,
                               const HitRecord& rec,
                               Color3& attenuation, Ray& scattered,
                               curandState* rng)
{
    switch (m.type) {
    case MAT_LAMBERTIAN: {
        // diffuse: cosine-weighted hemisphere around the normal
        Vec3 dir = rec.normal + random_unit_vector(rng);
        if (length_squared(dir) < 1e-8f) dir = rec.normal;
        scattered   = Ray{ rec.p, dir };
        attenuation = m.albedo;
        return true;
    }
    case MAT_METAL: {
        // mirror reflection, blurred by `fuzz` (roughness)
        Vec3 reflected = reflect(unit_vector(r_in.dir), rec.normal);
        scattered   = Ray{ rec.p, reflected + m.fuzz * random_in_unit_sphere(rng) };
        attenuation = m.albedo;
        return dot(scattered.dir, rec.normal) > 0.0f;   // below surface → absorbed
    }
    case MAT_DIELECTRIC: {
        attenuation = Color3(1.0f, 1.0f, 1.0f);          // clear glass
        float ratio = rec.front_face ? (1.0f / m.ior) : m.ior;
        Vec3  ud    = unit_vector(r_in.dir);
        float cos_t = fminf(dot(-ud, rec.normal), 1.0f);
        float sin_t = sqrtf(1.0f - cos_t * cos_t);

        bool cannot_refract = ratio * sin_t > 1.0f;      // total internal reflection
        Vec3 dir = (cannot_refract || schlick(cos_t, ratio) > rnd(rng))
                       ? reflect(ud, rec.normal)         // reflect
                       : refract(ud, rec.normal, ratio); // refract (bend)
        scattered = Ray{ rec.p, dir };
        return true;
    }
    }
    return false;
}

// -------------------------- sphere intersection ----------------------------
__device__ inline bool hit_sphere(int i, const Sphere* __restrict__ spheres,
                                  const Ray& r, float t_min, float t_max,
                                  HitRecord& rec)
{
    const Sphere& s = spheres[i];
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
    rec.t   = root;
    rec.p   = ray_at(r, root);
    rec.mat = s.mat;
    Vec3 outward = (rec.p - s.center) * (1.0f / s.radius);
    set_face_normal(rec, r, outward);
    return true;
}

//  Brute-force scene traversal — THE function step 5 (BVH) and step 6
//  (RT cores) replace. Everything else in this file stays identical.
__device__ inline bool hit_scene(const Ray& r, float t_min, float t_max,
                                 const Sphere* __restrict__ spheres, int n,
                                 HitRecord& rec)
{
    HitRecord tmp;
    bool  hit_any = false;
    float closest = t_max;
    for (int i = 0; i < n; ++i)
        if (hit_sphere(i, spheres, r, t_min, closest, tmp)) {
            hit_any = true;
            closest = tmp.t;
            rec     = tmp;
        }
    return hit_any;
}

// --------------------------------- camera ----------------------------------
//  look-at basis + vertical FOV + a thin lens for depth of field.
struct Camera {
    Point3 origin;
    Vec3   lower_left, horizontal, vertical;   // the virtual screen
    Vec3   u, v, w;                            // right, up, backward basis
    float  lens_radius;

    __device__ Ray get_ray(float s, float t, curandState* rng) const {
        // depth of field: start the ray at a random point on the lens disk
        Vec3 rd     = random_in_unit_disk(rng);
        Vec3 offset = u * (rd.x * lens_radius) + v * (rd.y * lens_radius);
        Vec3 dir    = lower_left + s * horizontal + t * vertical - origin - offset;
        return Ray{ origin + offset, dir };
    }
};

// Host-side constructor: runs on the CPU, result is copied to the GPU as a
// plain kernel argument (Camera is a POD — that's the point of PODs).
static Camera make_camera(Point3 lookfrom, Point3 lookat, Vec3 vup,
                          float vfov_deg, float aspect, float aperture,
                          float focus_dist)
{
    Camera c;
    float theta       = vfov_deg * 3.14159265f / 180.0f;
    float viewport_h  = 2.0f * tanf(theta * 0.5f);
    float viewport_w  = aspect * viewport_h;

    c.w = unit_vector(lookfrom - lookat);     // backward
    c.u = unit_vector(cross(vup, c.w));       // right
    c.v = cross(c.w, c.u);                    // up

    c.origin      = lookfrom;
    c.horizontal  = c.u * (viewport_w * focus_dist);
    c.vertical    = c.v * (viewport_h * focus_dist);
    c.lower_left  = c.origin - c.horizontal * 0.5f
                             - c.vertical   * 0.5f
                             - c.w * focus_dist;
    c.lens_radius = aperture * 0.5f;
    return c;
}

//  The sky = our environment light (misses pick up its radiance).
__device__ inline Color3 sky(const Vec3& dir)
{
    float t = 0.5f * (dir.y + 1.0f);
    return Color3(1, 1, 1) + (Color3(0.5f, 0.7f, 1.0f) - Color3(1, 1, 1)) * t;
}

// ------------------------------- the kernels -------------------------------
#define MAX_BOUNCES 32

__global__ void init_rng(curandState* states, int n)
{
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n) return;
    curand_init(42u, (unsigned)p, 0, &states[p]);   // one stream per pixel
}

// One path-traced sample per pixel, added to accum[] — the SAME iterative
// loop you learned in step 3; only scatter() got richer.
__global__ void render(Color3* accum, curandState* states, Camera cam,
                       const Sphere* __restrict__ spheres, int nSpheres,
                       const Material* __restrict__ mats,
                       int width, int height)
{
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ix >= width || iy >= height) return;
    int p = iy * width + ix;
    curandState* rng = &states[p];

    // (ix + jitter) / width covers [0,1) exactly; dividing by (width - 1)
    // would overshoot the viewport by one pixel.
    float u = (float(ix) + rnd(rng))              / float(width);    // AA jitter
    float v = (float(height - 1 - iy) + rnd(rng)) / float(height);   // bottom→top
    Ray ray = cam.get_ray(u, v, rng);

    Color3 radiance(0, 0, 0);
    Color3 throughput(1, 1, 1);

    for (int bounce = 0; bounce < MAX_BOUNCES; ++bounce) {
        HitRecord rec;
        if (!hit_scene(ray, 0.001f, 1e30f, spheres, nSpheres, rec)) {
            radiance += throughput * sky(ray.dir);
            break;
        }
        const Material& m = mats[rec.mat];
        Color3 atten; Ray next;
        if (!scatter(m, ray, rec, atten, next, rng)) break;   // absorbed
        throughput *= atten;
        ray = next;
    }
    accum[p] += radiance;
}

// --------------------------- scene (host, once) ----------------------------
//  Deterministic LCG (not rand()) → the scene is byte-identical on every
//  machine and every run — vital when comparing renderers (or step 5!) —
//  PROVIDED every frand() call is its own statement (see below).
static unsigned int g_seed = 42;
static float frand()
{
    g_seed = g_seed * 1664525u + 1013904223u;
    return float(g_seed & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

static void build_scene(std::vector<Sphere>& spheres,
                        std::vector<Material>& mats)
{
    // ground: one enormous sphere (r = 1000) under everything
    mats.push_back({ MAT_LAMBERTIAN, { 0.5f, 0.5f, 0.5f }, 0, 0 });
    spheres.push_back({ { 0, -1000, 0 }, 1000.0f, 0 });

    // hero #1: glass
    mats.push_back({ MAT_DIELECTRIC, { 1, 1, 1 }, 0, 1.5f });
    spheres.push_back({ { 0, 1, 0 }, 1.0f, 1 });

    // hero #2: matte brown
    mats.push_back({ MAT_LAMBERTIAN, { 0.4f, 0.2f, 0.1f }, 0, 0 });
    spheres.push_back({ { -4, 1, 0 }, 1.0f, 2 });

    // hero #3: chrome
    mats.push_back({ MAT_METAL, { 0.7f, 0.6f, 0.5f }, 0.0f, 0 });
    spheres.push_back({ { 4, 1, 0 }, 1.0f, 3 });

    // a 22x22 field of random minions
    const Point3 heroes[3] = { { 0, 1, 0 }, { -4, 1, 0 }, { 4, 1, 0 } };
    for (int a = -11; a < 11; ++a) {
        for (int b = -11; b < 11; ++b) {
            // Separate statements: C++ leaves the evaluation order of
            // constructor ARGUMENTS unspecified, so two frand() calls inside
            // one call could run in either order on different compilers.
            float cx = a + 0.9f * frand();
            float cz = b + 0.9f * frand();
            Point3 center(cx, 0.2f, cz);

            // keep a clearing around each hero
            bool too_close = false;
            for (int h = 0; h < 3; ++h)
                if (length(center - heroes[h]) < 1.3f) { too_close = true; break; }
            if (too_close) continue;

            float choose = frand();
            if (choose < 0.8f) {                                    // 80% diffuse
                float r = frand() * frand();      // one statement per channel:
                float g = frand() * frand();      // fixed evaluation order
                float bl = frand() * frand();
                Color3 albedo(r, g, bl);
                mats.push_back({ MAT_LAMBERTIAN, albedo, 0, 0 });
            } else if (choose < 0.95f) {                            // 15% metal
                float r = 0.5f + 0.5f * frand();
                float g = 0.5f + 0.5f * frand();
                float bl = 0.5f + 0.5f * frand();
                Color3 albedo(r, g, bl);
                mats.push_back({ MAT_METAL, albedo, frand() * 0.5f, 0 });
            } else {                                                // 5% glass
                mats.push_back({ MAT_DIELECTRIC, { 1, 1, 1 }, 0, 1.5f });
            }
            spheres.push_back({ center, 0.2f, int(mats.size()) - 1 });
        }
    }
}

// --------------------------------- host ------------------------------------
int main(int argc, char** argv)
{
    const int W       = argc > 1 ? atoi(argv[1]) : 800;
    const int H       = argc > 2 ? atoi(argv[2]) : 450;
    const int SAMPLES = argc > 3 ? atoi(argv[3]) : 100;
    const size_t N    = size_t(W) * size_t(H);
    const float ASPECT = float(W) / float(H);

    std::vector<Sphere>   spheres;
    std::vector<Material> mats;
    build_scene(spheres, mats);
    printf("scene: %d spheres, %d materials, %d bounces max\n",
           int(spheres.size()), int(mats.size()), MAX_BOUNCES);

    // ~10 KB of scene data would still FIT in 64 KB of __constant__ memory,
    // but constant memory only shines when a warp reads ONE address. Step 5's
    // BVH makes lanes read different spheres, which the constant cache
    // serializes — so the scene lives in global memory, read through L1/L2.
    Sphere*   d_spheres;
    Material* d_mats;
    CUDA_CHECK(cudaMalloc(&d_spheres, spheres.size() * sizeof(Sphere)));
    CUDA_CHECK(cudaMalloc(&d_mats,    mats.size()    * sizeof(Material)));
    CUDA_CHECK(cudaMemcpy(d_spheres, spheres.data(), spheres.size() * sizeof(Sphere), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_mats,    mats.data(),    mats.size()    * sizeof(Material), cudaMemcpyHostToDevice));

    Color3*      d_accum;
    curandState* d_rng;
    CUDA_CHECK(cudaMalloc(&d_accum, N * sizeof(Color3)));
    CUDA_CHECK(cudaMalloc(&d_rng,   N * sizeof(curandState)));
    CUDA_CHECK(cudaMemset(d_accum, 0, N * sizeof(Color3)));

    Camera cam = make_camera(
        Point3(13, 2, 3),          // eye: outside the field, looking back
        Point3(0, 0, 0),           // target
        Vec3(0, 1, 0),             // up
        20.0f,                     // vertical FOV (telephoto — see the whole field)
        ASPECT,
        0.1f,                      // aperture → subtle bokeh
        10.0f);                    // focus distance → heroes are sharp

    {
        int threads = 256;
        int blocks  = int((N + threads - 1) / threads);
        init_rng<<<blocks, threads>>>(d_rng, int(N));
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    dim3 threads(16, 16);
    dim3 blocks((W + 15) / 16, (H + 15) / 16);

    cudaEvent_t t0, t1;
    cudaEventCreate(&t0);  cudaEventCreate(&t1);
    cudaEventRecord(t0);

    for (int s = 0; s < SAMPLES; ++s) {
        render<<<blocks, threads>>>(d_accum, d_rng, cam,
                                    d_spheres, int(spheres.size()), d_mats, W, H);
        if ((s + 1) % 25 == 0 || s + 1 == SAMPLES) {
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());
            printf("  %d / %d samples\n", s + 1, SAMPLES);
        }
    }
    cudaEventRecord(t1);
    CUDA_CHECK(cudaEventSynchronize(t1));
    float ms;  CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));

    Color3* h_img = (Color3*)malloc(N * sizeof(Color3));
    CUDA_CHECK(cudaMemcpy(h_img, d_accum, N * sizeof(Color3), cudaMemcpyDeviceToHost));

    FILE* f = fopen("out04.ppm", "wb");
    fprintf(f, "P6\n%d %d\n255\n", W, H);
    for (int i = 0; i < int(N); ++i) {
        Color3 c = clamp01(h_img[i] * (1.0f / float(SAMPLES)));
        Color3 g(sqrtf(c.x), sqrtf(c.y), sqrtf(c.z));   // gamma ≈ 2
        unsigned char rgb[3];
        rgb[0] = (unsigned char)(255.99f * g.x);
        rgb[1] = (unsigned char)(255.99f * g.y);
        rgb[2] = (unsigned char)(255.99f * g.z);
        fwrite(rgb, 1, 3, f);
    }
    fclose(f);

    printf("wrote out04.ppm\n");
    printf("GPU: %.1f s, %.1f M primary rays/s (camera samples, not all bounces)\n",
           ms / 1000.0f, (double(W) * H * SAMPLES) / (ms * 1000.0));
    printf("next: build 05_bvh.cu and watch the same image render much faster\n");

    cudaFree(d_spheres);  cudaFree(d_mats);
    cudaFree(d_accum);    cudaFree(d_rng);
    free(h_img);
    return 0;
}
