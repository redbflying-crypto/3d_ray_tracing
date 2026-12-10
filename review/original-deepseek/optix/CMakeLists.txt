# OptiX "RT core hello" build
#
#   cmake -B build -DOPTIX_SDK="C:/ProgramData/NVIDIA Corporation/OptiX SDK 8.1.0" ..
#   cmake --build build --config Release
#   build\Release\rtx_hello.exe
#
# Requires: CUDA toolkit (nvcc) + the free OptiX SDK headers.
cmake_minimum_required(VERSION 3.24)
project(optix_rtx_hello LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)

# Point this at your OptiX SDK folder (the one containing include\optix.h)
set(OPTIX_SDK "C:/ProgramData/NVIDIA Corporation/OptiX SDK 8.1.0" CACHE PATH "OptiX SDK root folder")

find_package(CUDAToolkit REQUIRED)

add_executable(rtx_hello rtcore_hello.cu)
target_include_directories(rtx_hello PRIVATE "${OPTIX_SDK}/include")

# The SAME source is compiled a second time to PTX: OptiX consumes PTX,
# not object files. We drop it next to the .exe, which loads it at runtime
# (the official samples embed the PTX instead — same idea, one extra step).
add_custom_command(TARGET rtx_hello POST_BUILD
    COMMAND ${CUDAToolkit_NVCC_EXECUTABLE} -ptx
            -I"${OPTIX_SDK}/include"
            -o "$<TARGET_FILE_DIR:rtx_hello>/rtcore_hello.ptx"
            "${CMAKE_CURRENT_SOURCE_DIR}/rtcore_hello.cu"
    COMMENT "Compiling OptiX PTX (device programs)")

# optixInit() needs the OptiX runtime DLL from the SDK at runtime.
# Copy whatever liboptix*.dll the SDK ships next to the executable.
file(GLOB OPTIX_RUNTIME_DLLS
     "${OPTIX_SDK}/liboptix*.dll"
     "${OPTIX_SDK}/lib/liboptix*.dll"
     "${OPTIX_SDK}/bin/liboptix*.dll")
if(OPTIX_RUNTIME_DLLS)
    add_custom_command(TARGET rtx_hello POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                ${OPTIX_RUNTIME_DLLS} "$<TARGET_FILE_DIR:rtx_hello>"
        COMMENT "Copying OptiX runtime DLL")
else()
    message(WARNING "No liboptix*.dll found under the SDK folder — you may need to copy it next to the .exe manually.")
endif()
