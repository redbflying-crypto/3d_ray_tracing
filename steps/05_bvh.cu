// ============================================================================
//  STEP 5 — Build your own BVH: same image, far fewer intersection tests
//  Lesson: docs/lesson-5-bvh-and-performance.md
//
//  Build:   nvcc -O3 -arch=sm_75 -o 05_bvh.exe 05_bvh.cu
//  Run:     05_bvh.exe [width] [height] [samples]     (writes out05.ppm)
//
//  What you learn: a host-built median-split BVH in a flat array, a
//  stack-based traversal kernel with the branchless slab test, and honest
//  A/B timing (brute force vs BVH) with cudaEvents. It checks that the two
//  render the same image — the tree only changes the ORDER of the same
//  computations (exact up to ties between equally distant hits).
//
//  KNOWN WEAKNESS (on purpose — see lesson 5 and labs/lab5_bvh.py): the
//  r = 1000 ground sphere makes Y the "longest axis", so the median split
//  divides a pile of spheres that all have y = 0.2. Expect ~10x fewer tests,
//  not 30x. Exercise: replace the split with binned SAH (lab 5 measures ~22x).
//
//  This is also the last step before the RT core: BVH traversal with box
//  tests, plus a (watertight) triangle test, is the job your 2080 Ti does in
//  fixed-function hardware (next: optix/rtcore_hello.cu).
// ============================================================================

#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>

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
__host__ __device__ inline Vec3 vmin(const Vec3& a, const Vec3& b)
{ return Vec3(fminf(a.x, b.x), fminf(a.y, b.y), fminf(a.z, b.z)); }
__host__ __device__ inline Vec3 vmax(const Vec3& a, const Vec3& b)
{ return Vec3(fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z)); }

struct Ray { Point3 origin; Vec3 dir; };
__host__ __device__ inline Point3 ray_at(const Ray& r, float t) { return r.origin + r.dir * t; }

// --------------------- materials (same as step 4) --------------------------
enum MatType { MAT_LAMBERTIAN, MAT_METAL, MAT_DIELECTRIC };
struct Material { MatType type; Color3 albedo; float fuzz; float ior; };
struct Sphere   { Point3 center; float radius; int mat; };
struct HitRecord { Point3 p; Vec3 normal; float t; bool front_face; int mat; };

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
__host__ __device__ inline Vec3 reflect(const Vec3& v, const Vec3& n)
{ return v - 2.0f * dot(v, n) * n; }

__host__ __device__ inline Vec3 refract(const Vec3& uv, const Vec3& n,
                                        float etai_over_etat)
{
    float cos_theta   = fminf(dot(-uv, n), 1.0f);
    Vec3  r_out_perp  =  (uv + n * cos_theta) * etai_over_etat;
    Vec3  r_out_parll =  n * (-sqrtf(fabsf(1.0f - length_squared(r_out_perp))));
    return r_out_perp + r_out_parll;
}
__host__ __device__ inline float schlick(float cosine, float ratio)
{
    float r0 = (1.0f - ratio) / (1.0f + ratio);
    r0 = r0 * r0;
    return r0 + (1.0f - r0) * powf(1.0f - cosine, 5.0f);
}

// --------------------------- material scattering ---------------------------
__device__ inline bool scatter(const Material& m, const Ray& r_in,
                               const HitRecord& rec,
                               Color3& attenuation, Ray& scattered,
                               curandState* rng)
{
    switch (m.type) {
    case MAT_LAMBERTIAN: {
        Vec3 dir = rec.normal + random_unit_vector(rng);
        if (length_squared(dir) < 1e-8f) dir = rec.normal;
        scattered   = Ray{ rec.p, dir };
        attenuation = m.albedo;
        return true;
    }
    case MAT_METAL: {
        Vec3 reflected = reflect(unit_vector(r_in.dir), rec.normal);
        scattered   = Ray{ rec.p, reflected + m.fuzz * random_in_unit_sphere(rng) };
        attenuation = m.albedo;
        return dot(scattered.dir, rec.normal) > 0.0f;
    }
    case MAT_DIELECTRIC: {
        attenuation = Color3(1.0f, 1.0f, 1.0f);
        float ratio = rec.front_face ? (1.0f / m.ior) : m.ior;
        Vec3  ud    = unit_vector(r_in.dir);
        float cos_t = fminf(dot(-ud, rec.normal), 1.0f);
        float sin_t = sqrtf(1.0f - cos_t * cos_t);
        bool cannot_refract = ratio * sin_t > 1.0f;
        Vec3 dir = (cannot_refract || schlick(cos_t, ratio) > rnd(rng))
                       ? reflect(ud, rec.normal)
                       : refract(ud, rec.normal, ratio);
        scattered = Ray{ rec.p, dir };
        return true;
    }
    }
    return false;
}

// ============================ THE BVH ======================================
//  A node = an AABB containing everything below it. Interior nodes point to
//  two children; leaves hold up to LEAF_SIZE spheres — as a CONTIGUOUS range
//  in spheres[] (the build reorders the spheres so this is true).
//
//  Flat array, children by index (never pointers): host pointers are
//  meaningless on the device, indices survive the copy, and a flat array
//  uploads with one cudaMemcpy (and packs densely in cache).
struct BVHNode {
    Vec3 bmin, bmax;
    int  left  = -1;   // interior: child node indices
    int  right = -1;
    int  start = -1;   // leaf: first sphere index (contiguous!)
    int  count = -1;   // leaf: number of spheres
};
#define LEAF_SIZE 4

// --------------------------- host: build the tree --------------------------
//  Median split on the widest axis — the simplest decent BVH. (Real ones:
//  SAH — surface-area heuristic — see the lesson's exercises.)
//
//  NOTE the pattern: we write node fields by INDEX after recursion returns,
//  because push_back inside the recursion can reallocate the vector and
//  invalidate any references we hold. (Classic C++ trap!)
static int bvh_build(std::vector<BVHNode>& nodes, std::vector<Sphere>& spheres,
                     int start, int count)
{
    int idx = int(nodes.size());
    nodes.push_back(BVHNode{});

    // AABB of all spheres in [start, start+count)
    Vec3 bmin( 1e30f,  1e30f,  1e30f);
    Vec3 bmax(-1e30f, -1e30f, -1e30f);
    for (int i = start; i < start + count; ++i) {
        bmin = vmin(bmin, spheres[i].center - spheres[i].radius);
        bmax = vmax(bmax, spheres[i].center + spheres[i].radius);
    }

    if (count <= LEAF_SIZE) {
        nodes[idx].bmin  = bmin;  nodes[idx].bmax  = bmax;
        nodes[idx].start = start; nodes[idx].count = count;
        return idx;
    }

    // split on the longest axis, at the median sphere center
    Vec3  extent = bmax - bmin;
    int   axis   = extent.x > extent.y ? (extent.x > extent.z ? 0 : 2)
                                       : (extent.y > extent.z ? 1 : 2);
    int   mid    = count / 2;
    std::nth_element(spheres.begin() + start,
                     spheres.begin() + start + mid,
                     spheres.begin() + start + count,
                     [axis](const Sphere& a, const Sphere& b) {
                         return (axis == 0 ? a.center.x : axis == 1 ? a.center.y
                                                                     : a.center.z)
                              < (axis == 0 ? b.center.x : axis == 1 ? b.center.y
                                                                    : b.center.z);
                     });

    int l = bvh_build(nodes, spheres, start, mid);
    int r = bvh_build(nodes, spheres, start + mid, count - mid);

    nodes[idx].bmin  = bmin;   // union of both children (same range!)
    nodes[idx].bmax  = bmax;
    nodes[idx].left  = l;
    nodes[idx].right = r;
    return idx;
}

// --------------------- device: ray vs AABB (slab test) ---------------------
//  Intersect the ray's span against each axis slab; the box is hit iff the
//  three per-axis intervals overlap. With the PRECOMPUTED inverse direction
//  there is not one division in the traversal loop. Branchless: min/max
//  with ±inf behave correctly; the rare NaN corner (ray exactly on a slab
//  plane) costs ~1e-7 accuracy — fine (see Majercik et al., JCGT 2018, or
//  Ray Tracing Gems II ch. 2, for the robust version).
__device__ inline bool hit_aabb(const Vec3& bmin, const Vec3& bmax,
                                const Point3& org, const Vec3& inv_dir,
                                float t_min, float t_max)
{
    float a0 = (bmin.x - org.x) * inv_dir.x;
    float a1 = (bmax.x - org.x) * inv_dir.x;
    t_min = fmaxf(t_min, fminf(a0, a1));
    t_max = fminf(t_max, fmaxf(a0, a1));

    float b0 = (bmin.y - org.y) * inv_dir.y;
    float b1 = (bmax.y - org.y) * inv_dir.y;
    t_min = fmaxf(t_min, fminf(b0, b1));
    t_max = fminf(t_max, fmaxf(b0, b1));

    float c0 = (bmin.z - org.z) * inv_dir.z;
    float c1 = (bmax.z - org.z) * inv_dir.z;
    t_min = fmaxf(t_min, fminf(c0, c1));
    t_max = fminf(t_max, fmaxf(c0, c1));

    return t_max > t_min;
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

// ------------------------ device: traverse the tree ------------------------
//  Iterative, with an explicit stack in local memory (NO recursion in a
//  kernel!). Depth of this tree is ~log2(490/4) ≈ 7, so 32 entries is
//  generous headroom. t_max tightens exactly like the brute-force loop —
//  prunes subtrees that can't beat the current best hit.
__device__ inline bool hit_bvh(const Ray& r, float t_min, float t_max,
                               const BVHNode* __restrict__ nodes,
                               const Sphere*   __restrict__ spheres,
                               HitRecord& rec)
{
    int stack[32];
    int sp = 0;
    stack[sp++] = 0;                       // start at the root

    const Vec3 inv_dir(1.0f / r.dir.x, 1.0f / r.dir.y, 1.0f / r.dir.z);

    HitRecord tmp;
    bool  hit_any = false;
    float closest = t_max;

    while (sp > 0) {
        const BVHNode& n = nodes[stack[--sp]];

        if (!hit_aabb(n.bmin, n.bmax, r.origin, inv_dir, t_min, closest))
            continue;                      // whole subtree can't be hit — skip it

        if (n.count >= 0) {                // leaf: test its spheres
            for (int i = n.start; i < n.start + n.count; ++i)
                if (hit_sphere(i, spheres, r, t_min, closest, tmp)) {
                    hit_any = true;
                    closest = tmp.t;
                    rec     = tmp;
                }
        } else {                           // interior: descend
            stack[sp++] = n.left;
            stack[sp++] = n.right;
        }
    }
    return hit_any;
}

//  Brute force (for the A/B test): every ray tests every sphere.
__device__ inline bool hit_scene_brute(const Ray& r, float t_min, float t_max,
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
struct Camera {
    Point3 origin;
    Vec3   lower_left, horizontal, vertical;
    Vec3   u, v, w;
    float  lens_radius;
    __device__ Ray get_ray(float s, float t, curandState* rng) const {
        Vec3 rd     = random_in_unit_disk(rng);
        Vec3 offset = u * (rd.x * lens_radius) + v * (rd.y * lens_radius);
        Vec3 dir    = lower_left + s * horizontal + t * vertical - origin - offset;
        return Ray{ origin + offset, dir };
    }
};

static Camera make_camera(Point3 lookfrom, Point3 lookat, Vec3 vup,
                          float vfov_deg, float aspect, float aperture,
                          float focus_dist)
{
    Camera c;
    float theta      = vfov_deg * 3.14159265f / 180.0f;
    float viewport_h = 2.0f * tanf(theta * 0.5f);
    float viewport_w = aspect * viewport_h;
    c.w = unit_vector(lookfrom - lookat);
    c.u = unit_vector(cross(vup, c.w));
    c.v = cross(c.w, c.u);
    c.origin      = lookfrom;
    c.horizontal  = c.u * (viewport_w * focus_dist);
    c.vertical    = c.v * (viewport_h * focus_dist);
    c.lower_left  = c.origin - c.horizontal * 0.5f - c.vertical * 0.5f
                             - c.w * focus_dist;
    c.lens_radius = aperture * 0.5f;
    return c;
}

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
    curand_init(42u, (unsigned)p, 0, &states[p]);
}

//  ONE kernel, TWO versions via a template parameter — the compiler
//  specializes both; `if constexpr`-style branching costs nothing at runtime.
//  (On older CUDA: a plain if (UseBVH) is also fine — both sides are cheap.)
template <bool UseBVH>
__global__ void render(Color3* accum, curandState* states, Camera cam,
                       const Sphere*    __restrict__ spheres, int nSpheres,
                       const Material*  __restrict__ mats,
                       const BVHNode*   __restrict__ nodes,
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
        // *** the only line that differs from step 4's brute-force path ***
        bool hit = UseBVH ? hit_bvh(ray, 0.001f, 1e30f, nodes, spheres, rec)
                          : hit_scene_brute(ray, 0.001f, 1e30f, spheres, nSpheres, rec);
        if (!hit) {
            radiance += throughput * sky(ray.dir);
            break;
        }
        const Material& m = mats[rec.mat];
        Color3 atten; Ray next;
        if (!scatter(m, ray, rec, atten, next, rng)) break;
        throughput *= atten;
        ray = next;
    }
    accum[p] += radiance;
}

// --------------------------- scene (host, once) ----------------------------
static unsigned int g_seed = 42;
static float frand()
{
    g_seed = g_seed * 1664525u + 1013904223u;
    return float(g_seed & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

static void build_scene(std::vector<Sphere>& spheres,
                        std::vector<Material>& mats)
{
    mats.push_back({ MAT_LAMBERTIAN, { 0.5f, 0.5f, 0.5f }, 0, 0 });
    spheres.push_back({ { 0, -1000, 0 }, 1000.0f, 0 });

    mats.push_back({ MAT_DIELECTRIC, { 1, 1, 1 }, 0, 1.5f });
    spheres.push_back({ { 0, 1, 0 }, 1.0f, 1 });

    mats.push_back({ MAT_LAMBERTIAN, { 0.4f, 0.2f, 0.1f }, 0, 0 });
    spheres.push_back({ { -4, 1, 0 }, 1.0f, 2 });

    mats.push_back({ MAT_METAL, { 0.7f, 0.6f, 0.5f }, 0.0f, 0 });
    spheres.push_back({ { 4, 1, 0 }, 1.0f, 3 });

    const Point3 heroes[3] = { { 0, 1, 0 }, { -4, 1, 0 }, { 4, 1, 0 } };
    for (int a = -11; a < 11; ++a) {
        for (int b = -11; b < 11; ++b) {
            // Separate statements: C++ leaves the evaluation order of
            // constructor ARGUMENTS unspecified, so two frand() calls inside
            // one call could run in either order on different compilers.
            float cx = a + 0.9f * frand();
            float cz = b + 0.9f * frand();
            Point3 center(cx, 0.2f, cz);
            bool too_close = false;
            for (int h = 0; h < 3; ++h)
                if (length(center - heroes[h]) < 1.3f) { too_close = true; break; }
            if (too_close) continue;

            float choose = frand();
            if (choose < 0.8f) {
                float r = frand() * frand();      // one statement per channel:
                float g = frand() * frand();      // fixed evaluation order
                float bl = frand() * frand();
                Color3 albedo(r, g, bl);
                mats.push_back({ MAT_LAMBERTIAN, albedo, 0, 0 });
            } else if (choose < 0.95f) {
                float r = 0.5f + 0.5f * frand();
                float g = 0.5f + 0.5f * frand();
                float bl = 0.5f + 0.5f * frand();
                Color3 albedo(r, g, bl);
                mats.push_back({ MAT_METAL, albedo, frand() * 0.5f, 0 });
            } else {
                mats.push_back({ MAT_DIELECTRIC, { 1, 1, 1 }, 0, 1.5f });
            }
            spheres.push_back({ center, 0.2f, int(mats.size()) - 1 });
        }
    }
}

// --------------------------------- host ------------------------------------
static double checksum(const Color3* img, size_t n)
{
    double s = 0;
    for (size_t i = 0; i < n; ++i) s += img[i].x + img[i].y + img[i].z;
    return s;
}

int main(int argc, char** argv)
{
    const int W       = argc > 1 ? atoi(argv[1]) : 800;
    const int H       = argc > 2 ? atoi(argv[2]) : 450;
    const int SAMPLES = argc > 3 ? atoi(argv[3]) : 100;
    const size_t N    = size_t(W) * size_t(H);
    const float ASPECT = float(W) / float(H);

    // --- build scene, then build the BVH over it (this REORDERS spheres!) --
    std::vector<Sphere>   spheres;
    std::vector<Material> mats;
    build_scene(spheres, mats);

    std::vector<BVHNode> nodes;
    int root = bvh_build(nodes, spheres, 0, int(spheres.size()));
    (void)root;   // traversal starts at index 0 = the root
    printf("scene: %d spheres | BVH: %d nodes (leaf = up to %d spheres)\n",
           int(spheres.size()), int(nodes.size()), LEAF_SIZE);

    // --- upload EVERYTHING after the reorder --------------------------------
    Sphere*   d_spheres;  Material* d_mats;  BVHNode* d_nodes;
    CUDA_CHECK(cudaMalloc(&d_spheres, spheres.size() * sizeof(Sphere)));
    CUDA_CHECK(cudaMalloc(&d_mats,    mats.size()    * sizeof(Material)));
    CUDA_CHECK(cudaMalloc(&d_nodes,   nodes.size()   * sizeof(BVHNode)));
    CUDA_CHECK(cudaMemcpy(d_spheres, spheres.data(), spheres.size() * sizeof(Sphere),  cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_mats,    mats.data(),    mats.size()    * sizeof(Material), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nodes,   nodes.data(),   nodes.size()   * sizeof(BVHNode),  cudaMemcpyHostToDevice));

    Color3*      d_accum;
    curandState* d_rng;
    CUDA_CHECK(cudaMalloc(&d_accum, N * sizeof(Color3)));
    CUDA_CHECK(cudaMalloc(&d_rng,   N * sizeof(curandState)));

    Camera cam = make_camera(Point3(13, 2, 3), Point3(0, 0, 0), Vec3(0, 1, 0),
                             20.0f, ASPECT, 0.1f, 10.0f);

    dim3 threads(16, 16);
    dim3 blocks((W + 15) / 16, (H + 15) / 16);

    Color3* h_img = (Color3*)malloc(N * sizeof(Color3));
    double sum_bvh = 0, sum_brute = 0;
    float  ms_bvh = 0, ms_brute = 0;
    int    nSpheres = int(spheres.size());

    // ================= PASS 1: BVH — this one writes the image ==============
    {
        CUDA_CHECK(cudaMemset(d_accum, 0, N * sizeof(Color3)));
        int t = 256, b = int((N + t - 1) / t);
        init_rng<<<b, t>>>(d_rng, int(N));           // reset RNG streams so
        CUDA_CHECK(cudaDeviceSynchronize());          // both passes are identical

        cudaEvent_t t0, t1;
        cudaEventCreate(&t0);  cudaEventCreate(&t1);
        cudaEventRecord(t0);
        for (int s = 0; s < SAMPLES; ++s)
            render<true><<<blocks, threads>>>(d_accum, d_rng, cam, d_spheres,
                                              nSpheres, d_mats, d_nodes, W, H);
        CUDA_CHECK(cudaGetLastError());
        cudaEventRecord(t1);
        CUDA_CHECK(cudaEventSynchronize(t1));
        CUDA_CHECK(cudaEventElapsedTime(&ms_bvh, t0, t1));

        CUDA_CHECK(cudaMemcpy(h_img, d_accum, N * sizeof(Color3), cudaMemcpyDeviceToHost));
        sum_bvh = checksum(h_img, N);
    }

    // ================= PASS 2: brute force — timing + identity proof ========
    {
        CUDA_CHECK(cudaMemset(d_accum, 0, N * sizeof(Color3)));
        int t = 256, b = int((N + t - 1) / t);
        init_rng<<<b, t>>>(d_rng, int(N));
        CUDA_CHECK(cudaDeviceSynchronize());

        cudaEvent_t t0, t1;
        cudaEventCreate(&t0);  cudaEventCreate(&t1);
        cudaEventRecord(t0);
        for (int s = 0; s < SAMPLES; ++s)
            render<false><<<blocks, threads>>>(d_accum, d_rng, cam, d_spheres,
                                               nSpheres, d_mats, d_nodes, W, H);
        CUDA_CHECK(cudaGetLastError());
        cudaEventRecord(t1);
        CUDA_CHECK(cudaEventSynchronize(t1));
        CUDA_CHECK(cudaEventElapsedTime(&ms_brute, t0, t1));

        Color3* h_tmp = (Color3*)malloc(N * sizeof(Color3));
        CUDA_CHECK(cudaMemcpy(h_tmp, d_accum, N * sizeof(Color3), cudaMemcpyDeviceToHost));
        sum_brute = checksum(h_tmp, N);
        free(h_tmp);
    }

    // --- write the image (from the BVH pass) ---------------------------------
    FILE* f = fopen("out05.ppm", "wb");
    fprintf(f, "P6\n%d %d\n255\n", W, H);
    for (int i = 0; i < int(N); ++i) {
        Color3 c = clamp01(h_img[i] * (1.0f / float(SAMPLES)));
        Color3 g(sqrtf(c.x), sqrtf(c.y), sqrtf(c.z));
        unsigned char rgb[3];
        rgb[0] = (unsigned char)(255.99f * g.x);
        rgb[1] = (unsigned char)(255.99f * g.y);
        rgb[2] = (unsigned char)(255.99f * g.z);
        fwrite(rgb, 1, 3, f);
    }
    fclose(f);

    // --- the scoreboard -------------------------------------------------------
    double rays = double(W) * double(H) * double(SAMPLES);
    printf("\n--- results (%d samples, %d spheres) ----------------------\n", SAMPLES, nSpheres);
    // "rays" here = camera samples (W*H*spp); each sample traces ~2-3 segments.
    printf("brute force : %8.1f ms   %7.1f M primary rays/s\n", ms_brute, rays / (ms_brute * 1000.0));
    printf("bvh         : %8.1f ms   %7.1f M primary rays/s\n", ms_bvh,   rays / (ms_bvh   * 1000.0));
    printf("speedup     : %.1fx\n", ms_brute / ms_bvh);
    printf("identical image (checksum)? %s\n",
           fabs(sum_bvh - sum_brute) < 1e-9 * fabs(sum_bvh) + 1e-9 ? "YES" : "NO (!!)");
    printf("\nwrote out05.ppm\n");
    printf("Next: optix/rtcore_hello.cu — let the RT CORE do the traversal.\n");

    cudaFree(d_spheres);  cudaFree(d_mats);  cudaFree(d_nodes);
    cudaFree(d_accum);    cudaFree(d_rng);
    free(h_img);
    return 0;
}
