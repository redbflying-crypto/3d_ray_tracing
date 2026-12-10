// ============================================================================
//  RT CORE HELLO — one triangle, traced by hardware (OptiX 7.2+ / 8.x API)
//  Lesson: docs/lesson-6-rt-cores-and-optix.md
//
//  *** THIS ONE NEEDS THE FREE OPTIX SDK ***
//      https://developer.nvidia.com/optix  (7.x, 8.x, or 9.x)
//
//  Build (see CMakeLists.txt in this folder):
//      cmake -B build -DOPTIX_SDK="C:/ProgramData/NVIDIA Corporation/OptiX SDK 8.1.0" ..
//      cmake --build build --config Release
//      build\Release\rtx_hello.exe
//
//  WHAT THIS DEMONSTRATES: everything from steps 01-05 — camera ray
//  generation, hit shading, sky-on-miss — with ONE difference:
//  hit_scene() / hit_bvh() are GONE. A single optixTrace() call asks the
//  RT core to walk the acceleration structure and find the hit. The
//  __closesthit__ program below is called BY the hardware with the answer.
//
//  This file is written against the OptiX 7.2-8.x API surface and is meant
//  as a teaching reference. If a line disagrees with your SDK headers,
//  check the SDK's own "optixHello" sample — the API moves slowly, and the
//  concepts below are stable across every version.
//
//  How the build works (same trick the official samples use):
//    - nvcc compiles this file normally → the .exe (host side)
//    - nvcc -ptx compiles the SAME file → rtcore_hello.ptx (device side)
//    - at runtime the host loads the .ptx, OptiX compiles it for your GPU
// ============================================================================

#include <optix.h>          // device-side API: optixTrace, optixSetPayload...
#include <cuda_runtime.h>   // float3, cudaMemcpy...

// ============================================================================
//  DEVICE SIDE — your CUDA code, called by the RT core
// ============================================================================

// Launch parameters: a __constant__ struct visible in every program.
// The name "params" MUST match pipelineLaunchParamsVariableName (host side).
struct Params {
    float3*              image;    // output framebuffer
    int                  width, height;
    OptixTraversableHandle handle; // the acceleration structure (the GAS)
    float3               v0, v1, v2;   // triangle vertices (for shading)
};
extern "C" {
    __constant__ Params params;
}

// ---- RAY GENERATION: your Lesson 1/2/4 camera code, verbatim -----------
// One launch thread per pixel — the same "one thread per pixel" model from
// step 01, but the index comes from OptiX, not threadIdx.
extern "C" __global__ void __raygen__rg()
{
    uint3 idx = optixGetLaunchIndex();
    uint3 dim = optixGetLaunchDimensions();

    // simple pinhole camera (compare: steps/02_sphere_normal.cu)
    float u = float(idx.x) / float(dim.x - 1);
    float v = float(dim.y - 1 - idx.y) / float(dim.y - 1);   // bottom→top
    float3 origin = make_float3(0.0f, 0.0f, 0.0f);
    float3 dir    = make_float3(-2.0f + 4.0f * u,
                                -1.0f + 2.0f * v,
                                -1.0f);

    // *** THE call. *** In steps 2-5 this was your hit_scene()/hit_bvh()
    // loop — hundreds of sphere tests, a traversal stack, divergence.
    // Here the RT core walks the BVH in fixed-function hardware and comes
    // back with the closest hit. Payload travels in 3 unsigned registers.
    unsigned int p0 = 0, p1 = 0, p2 = 0;
    optixTrace(params.handle,
               origin, dir,
               0.0f, 1e30f, 0.0f,     // tmin, tmax, rayTime (0 = no motion)
               0xFF,                   // visibility mask
               OPTIX_RAY_FLAG_NONE,
               0, 0, 0,                // SBT offset, stride, miss index
               p0, p1, p2);            // ← payload registers

    float3 result = make_float3(__uint_as_float(p0),
                                __uint_as_float(p1),
                                __uint_as_float(p2));
    params.image[idx.y * params.width + idx.x] = result;
}

// ---- MISS: your sky() function from steps 02-04, verbatim --------------
extern "C" __global__ void __miss__ms()
{
    float3 dir = optixGetWorldRayDirection();
    float  t   = 0.5f * (dir.y + 1.0f);
    float3 sky = make_float3(1.0f + t * (0.5f - 1.0f),
                             1.0f + t * (0.7f - 1.0f),
                             1.0f + t * (1.0f - 1.0f));
    optixSetPayload(0, __float_as_uint(sky.x));
    optixSetPayload(1, __float_as_uint(sky.y));
    optixSetPayload(2, __float_as_uint(sky.z));
}

// ---- CLOSEST HIT: your shading, with the intersection ALREADY DONE -----
// Notice what is NOT here: no sphere loop, no slab test, no traversal
// stack. The hardware found the triangle and the barycentric coordinates.
extern "C" __global__ void __closesthit__ch()
{
    // (barycentric intrinsics need OptiX 7.3+; on older versions read the
    //  built-in attributes instead — see the optixHello sample of your SDK)
    float2 bary = optixGetTriangleBarycentrics();
    float  u = bary.x, v = bary.y;            // weights of v1 and v2

    // shade by "which corner am I near": RGB triangle, the classic hello
    float3 color = make_float3(1.0f - u - v, u, v);
    optixSetPayload(0, __float_as_uint(color.x));
    optixSetPayload(1, __float_as_uint(color.y));
    optixSetPayload(2, __float_as_uint(color.z));
}

// ============================================================================
//  HOST SIDE — set up the pipeline, then launch
//  (guarded: skipped during the `nvcc -ptx` device-only compile pass)
// ============================================================================

#if !defined(__CUDA_ARCH__)

#include <optix_stubs.h>   // host-side API: optixInit, optixLaunch, ...

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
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

#define OPTIX_CHECK(call)                                                    \
    do {                                                                     \
        OptixResult r_ = (call);                                             \
        if (r_ != OPTIX_SUCCESS) {                                           \
            fprintf(stderr, "OptiX error %d at %s:%d\n",                     \
                    int(r_), __FILE__, __LINE__);                            \
            exit(1);                                                         \
        }                                                                    \
    } while (0)

// SBT records: [program header | your data], the unit of shader binding.
template <typename T>
struct SbtRecord {
    __align__(OPTIX_SBT_RECORD_ALIGNMENT) char header[OPTIX_SBT_RECORD_HEADER_SIZE];
    T data;
};
struct RayGenData {};                    // no extra data needed
struct MissData   { float unused; };     // (could hold a background color)
struct HitData    { float unused; };     // (this is where materials go!)

static std::string load_ptx(const char* path)
{
    FILE* f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr,
                "cannot open %s\n  -> build it with the CMake POST_BUILD step"
                " (nvcc -ptx) or run from the folder containing it.\n", path);
        exit(1);
    }
    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    fseek(f, 0, SEEK_SET);
    std::string ptx(size, '\0');
    if (fread(&ptx[0], 1, size, f) != (size_t)size) { fclose(f); exit(1); }
    fclose(f);
    return ptx;
}

int main()
{
    const int W = 800, H = 450;
    char log[2048];

    // ---- 1. CUDA + OptiX bootstrap ----------------------------------------
    CUDA_CHECK(cudaFree(0));                 // establish a CUDA context
    OPTIX_CHECK(optixInit());                // load the OptiX function table
                                             // (needs the SDK's liboptix
                                             //  DLL findable — CMake copies it)
    OptixDeviceContext context;
    OPTIX_CHECK(optixDeviceContextCreate(nullptr, nullptr, &context));

    // ---- 2. Module: our PTX → OptiX compiles it for the GPU ---------------
    std::string ptx = load_ptx("rtcore_hello.ptx");

    OptixModuleCompileOptions module_opts = {};
    OptixPipelineCompileOptions pipeline_opts = {};
    pipeline_opts.traversableGraphFlags        = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
    pipeline_opts.numPayloadValues             = 3;      // p0,p1,p2
    pipeline_opts.numAttributeValues           = 2;      // barycentrics
    pipeline_opts.pipelineLaunchParamsVariableName = "params";  // must match!

    OptixModule module;
    size_t log_size = sizeof(log);
    OPTIX_CHECK(optixModuleCreateFromPTX(context, &module_opts, &pipeline_opts,
                                         ptx.c_str(), ptx.size(),
                                         log, &log_size, &module));

    // ---- 3. Program groups: bind our entry points --------------------------
    OptixProgramGroupOptions pg_opts = {};
    OptixProgramGroupDesc rg_desc = {};
    rg_desc.kind                     = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    rg_desc.raygen.module            = module;
    rg_desc.raygen.entryFunctionName = "__raygen__rg";

    OptixProgramGroupDesc ms_desc = {};
    ms_desc.kind                   = OPTIX_PROGRAM_GROUP_KIND_MISS;
    ms_desc.miss.module            = module;
    ms_desc.miss.entryFunctionName = "__miss__ms";

    OptixProgramGroupDesc hg_desc = {};
    hg_desc.kind                          = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    hg_desc.hitgroup.moduleCU             = module;          // closest hit
    hg_desc.hitgroup.entryFunctionNameCU  = "__closesthit__ch";

    OptixProgramGroup raygen_group, miss_group, hitgroup_group;
    log_size = sizeof(log);
    OPTIX_CHECK(optixProgramGroupCreate(context, &rg_desc, 1, &pg_opts, log, &log_size, &raygen_group));
    log_size = sizeof(log);
    OPTIX_CHECK(optixProgramGroupCreate(context, &ms_desc, 1, &pg_opts, log, &log_size, &miss_group));
    log_size = sizeof(log);
    OPTIX_CHECK(optixProgramGroupCreate(context, &hg_desc, 1, &pg_opts, log, &log_size, &hitgroup_group));

    // ---- 4. Pipeline: link the programs together ----------------------------
    OptixProgramGroup program_groups[3] = { raygen_group, miss_group, hitgroup_group };
    OptixPipelineLinkOptions link_opts = {};
    link_opts.maxTraceDepth = 2;    // we trace once from raygen; headroom

    OptixPipeline pipeline;
    log_size = sizeof(log);
    OPTIX_CHECK(optixPipelineCreate(context, &pipeline_opts, &link_opts,
                                    program_groups, 3, log, &log_size, &pipeline));

    // Stack sizing (OptiX 7.2+ signature; check optix_types.h for yours).
    // With trace depth 1 and no recursion, small values are plenty.
    {
        OptixStackSizes ss[3];
        OPTIX_CHECK(optixProgramGroupGetStackSize(raygen_group,   &ss[0], context));
        OPTIX_CHECK(optixProgramGroupGetStackSize(miss_group,     &ss[1], context));
        OPTIX_CHECK(optixProgramGroupGetStackSize(hitgroup_group, &ss[2], context));
        unsigned int css = 0, dss = 0;
        for (int i = 0; i < 3; ++i) {
            css = (std::max)(css, ss[i].cssStackSize);
            dss = (std::max)(dss, ss[i].dssStackSize);
        }
        OPTIX_CHECK(optixPipelineSetStackSize(pipeline, dss, css * 2, 0, 1));
    }

    // ---- 5. ACCELERATION STRUCTURE — the RT core's BVH ----------------------
    //  ONE triangle. In a real app: millions of triangles, one GAS per mesh,
    //  plus an IAS over instances. The API and the hardware don't care.
    float3 vertices[3] = { make_float3(-0.6f, -0.35f, -1.2f),
                           make_float3( 0.6f, -0.35f, -1.2f),
                           make_float3( 0.15f, 0.55f, -1.2f) };
    float3* d_vertices;
    CUDA_CHECK(cudaMalloc(&d_vertices, sizeof(vertices)));
    CUDA_CHECK(cudaMemcpy(d_vertices, vertices, sizeof(vertices), cudaMemcpyHostToDevice));
    CUdeviceptr d_vertex_buffer = (CUdeviceptr)d_vertices;

    unsigned int geometry_flags = OPTIX_GEOMETRY_FLAG_NONE;
    OptixBuildInput build_input = {};
    build_input.type                              = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
    build_input.triangleArray.vertexFormat        = OPTIX_VERTEX_FORMAT_FLOAT3;
    build_input.triangleArray.vertexBuffers       = &d_vertex_buffer;
    build_input.triangleArray.numVertices         = 3;
    build_input.triangleArray.vertexStrideInBytes = sizeof(float3);
    build_input.triangleArray.numIndexTriplets    = 0;     // non-indexed
    build_input.triangleArray.indexBuffer         = 0;
    build_input.triangleArray.flags               = &geometry_flags;
    build_input.triangleArray.numSbtRecords       = 1;

    OptixAccelBuildOptions accel_opts = {};
    accel_opts.buildFlags = OPTIX_BUILD_FLAG_NONE;
    accel_opts.operation  = OPTIX_BUILD_OPERATION_BUILD;

    OptixAccelBufferSizes accel_sizes;
    OPTIX_CHECK(optixAccelComputeMemoryUsage(context, &accel_opts, &build_input, 1, &accel_sizes));

    CUdeviceptr d_temp_buffer, d_gas_buffer;
    CUDA_CHECK(cudaMalloc((void**)&d_temp_buffer, accel_sizes.tempSizeInBytes));
    CUDA_CHECK(cudaMalloc((void**)&d_gas_buffer,   accel_sizes.outputSizeInBytes));

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));

    OptixTraversableHandle gas = 0;
    OPTIX_CHECK(optixAccelBuild(context, stream, &accel_opts, &build_input, 1,
                                d_temp_buffer, accel_sizes.tempSizeInBytes,
                                d_gas_buffer,  accel_sizes.outputSizeInBytes,
                                &gas, nullptr, 0));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaFree((void*)d_temp_buffer));   // temp is done; the GAS
                                                  // buffer must stay ALIVE while
                                                  // the handle is traversed!

    // ---- 6. Framebuffer + launch params ------------------------------------
    float3* d_image;
    CUDA_CHECK(cudaMalloc(&d_image, size_t(W) * size_t(H) * sizeof(float3)));

    Params params = {};
    params.image = d_image;  params.width = W;  params.height = H;
    params.handle = gas;
    params.v0 = vertices[0];  params.v1 = vertices[1];  params.v2 = vertices[2];
    Params* d_params;
    CUDA_CHECK(cudaMalloc(&d_params, sizeof(Params)));
    CUDA_CHECK(cudaMemcpy(d_params, &params, sizeof(Params), cudaMemcpyHostToDevice));

    // ---- 7. Shader Binding Table: geometry → program ------------------------
    SbtRecord<RayGenData> rg_sbt = {};
    OPTIX_CHECK(optixSbtRecordPackHeader(raygen_group, &rg_sbt));
    SbtRecord<MissData> ms_sbt = {};
    OPTIX_CHECK(optixSbtRecordPackHeader(miss_group, &ms_sbt));
    SbtRecord<HitData> hg_sbt = {};
    OPTIX_CHECK(optixSbtRecordPackHeader(hitgroup_group, &hg_sbt));

    CUdeviceptr d_rg_sbt, d_ms_sbt, d_hg_sbt;
    CUDA_CHECK(cudaMalloc((void**)&d_rg_sbt, sizeof(rg_sbt)));
    CUDA_CHECK(cudaMalloc((void**)&d_ms_sbt, sizeof(ms_sbt)));
    CUDA_CHECK(cudaMalloc((void**)&d_hg_sbt, sizeof(hg_sbt)));
    CUDA_CHECK(cudaMemcpy((void*)d_rg_sbt, &rg_sbt, sizeof(rg_sbt), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy((void*)d_ms_sbt, &ms_sbt, sizeof(ms_sbt), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy((void*)d_hg_sbt, &hg_sbt, sizeof(hg_sbt), cudaMemcpyHostToDevice));

    OptixShaderBindingTable sbt = {};
    sbt.raygenRecord                = d_rg_sbt;
    sbt.missRecordBase              = d_ms_sbt;
    sbt.missRecordStrideInBytes     = sizeof(SbtRecord<MissData>);
    sbt.missRecordCount             = 1;
    sbt.hitgroupRecordBase          = d_hg_sbt;
    sbt.hitgroupRecordStrideInBytes = sizeof(SbtRecord<HitData>);
    sbt.hitgroupRecordCount         = 1;

    // ---- 8. LAUNCH — kernel<<<...>>> for ray tracing ------------------------
    //  (a game would put this in a loop with an accumulation buffer —
    //   exactly the step-03 pattern, with optixLaunch instead of <<<>>>.)
    OPTIX_CHECK(optixLaunch(context, stream, pipeline,
                            (CUdeviceptr)d_params, sizeof(Params),
                            &sbt, W, H, /*depth*/ 1));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    // ---- 9. Read back + write PPM --------------------------------------------
    float3* h_image = (float3*)malloc(size_t(W) * size_t(H) * sizeof(float3));
    CUDA_CHECK(cudaMemcpy(h_image, d_image, size_t(W) * size_t(H) * sizeof(float3),
                          cudaMemcpyDeviceToHost));
    FILE* f = fopen("out_optix.ppm", "wb");
    fprintf(f, "P6\n%d %d\n255\n", W, H);
    for (int i = 0; i < W * H; ++i) {
        unsigned char rgb[3];
        rgb[0] = (unsigned char)(255.99f * fminf(h_image[i].x, 1.0f));
        rgb[1] = (unsigned char)(255.99f * fminf(h_image[i].y, 1.0f));
        rgb[2] = (unsigned char)(255.99f * fminf(h_image[i].z, 1.0f));
        fwrite(rgb, 1, 3, f);
    }
    fclose(f);
    printf("wrote out_optix.ppm — one hardware-traced triangle over the sky\n");
    printf("now go back to step 03's accumulation loop, wrap THIS optixLaunch\n");
    printf("in it, and you have a real hardware path tracer.\n");

    CUDA_CHECK(cudaFree(d_vertices));
    CUDA_CHECK(cudaFree((void*)d_gas_buffer));
    CUDA_CHECK(cudaFree(d_image));
    CUDA_CHECK(cudaFree(d_params));
    CUDA_CHECK(cudaFree((void*)d_rg_sbt));
    CUDA_CHECK(cudaFree((void*)d_ms_sbt));
    CUDA_CHECK(cudaFree((void*)d_hg_sbt));
    CUDA_CHECK(cudaStreamDestroy(stream));
    free(h_image);
    return 0;
}

#endif // !__CUDA_ARCH__
