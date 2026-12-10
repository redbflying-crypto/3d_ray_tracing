# OptiX "RT core hello" build
#
#   cmake -B build -DOPTIX_SDK="C:/ProgramData/NVIDIA Corporation/OptiX SDK 8.1.0" .
#   cmake --build build --config Release
#   cd build\Release && rtx_hello.exe        (rtcore_hello.ptx sits next to it)
#
# Requires: CUDA toolkit (nvcc), the free OptiX SDK (headers only), and a
# display driver that supports that SDK version — since OptiX 7 the OptiX
# runtime ships inside the NVIDIA driver; there is no DLL to copy.
cmake_minimum_required(VERSION 3.24)
project(optix_rtx_hello LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)

# Point this at your OptiX SDK folder (the one containing include\optix.h)
set(OPTIX_SDK "C:/ProgramData/NVIDIA Corporation/OptiX SDK 8.1.0" CACHE PATH "OptiX SDK root folder")
# Virtual architecture for the OptiX PTX: no newer than your GPU (2080 Ti = 75).
set(OPTIX_PTX_ARCH "compute_75" CACHE STRING "PTX target for the OptiX programs")

if(NOT EXISTS "${OPTIX_SDK}/include/optix.h")
    message(FATAL_ERROR "optix.h not found under OPTIX_SDK=${OPTIX_SDK}/include")
endif()

find_package(CUDAToolkit REQUIRED)

# Host program. The OptiX device programs are excluded from this compile
# (they are guarded by RTCORE_DEVICE_PROGRAMS in the source).
add_executable(rtx_hello rtcore_hello.cu)
target_include_directories(rtx_hello PRIVATE "${OPTIX_SDK}/include")
target_link_libraries(rtx_hello PRIVATE CUDA::cudart ${CMAKE_DL_LIBS})

# Device programs: the SAME source compiled a second time, to PTX only, with
# RTCORE_DEVICE_PROGRAMS defined. OptiX consumes PTX (or OptiX-IR), not object
# files. We drop it next to the .exe, which loads it at runtime (the official
# samples embed it in the binary instead — same idea, one extra step).
add_custom_command(TARGET rtx_hello POST_BUILD
    COMMAND ${CUDAToolkit_NVCC_EXECUTABLE} -ptx -arch=${OPTIX_PTX_ARCH}
            -std=c++17 -lineinfo --use_fast_math -DRTCORE_DEVICE_PROGRAMS
            -I"${OPTIX_SDK}/include"
            -o "$<TARGET_FILE_DIR:rtx_hello>/rtcore_hello.ptx"
            "${CMAKE_CURRENT_SOURCE_DIR}/rtcore_hello.cu"
    COMMENT "Compiling OptiX programs to PTX")
