cmake_minimum_required(VERSION 3.20)
project(nebula)

# CPP setup
set(CMAKE_CXX_STANDARD 20)
if(MSVC)
    set(COMPILE_OPTIONS /permissive- /W3 -D_CRT_SECURE_NO_DEPRECATE /Zc:preprocessor /wd5105)
else()
    set(EXTRA_WARNINGS -Wfloat-conversion)
    set(COMPILE_OPTIONS -pedantic -Wall -Wextra ${EXTRA_WARNINGS}) # TODO: Add -Werror
endif()




# setup external libraries

find_package(Threads REQUIRED)

# Vulkan
find_package(Vulkan REQUIRED)
if(NOT Vulkan_FOUND)
    message(FATAL_ERROR "Vulkan SDK not found")
endif()
if(Vulkan_VERSION VERSION_LESS "1.3.0")
    message(FATAL_ERROR "Vulkan SDK is too old. nebula requires 1.3 or newer")
endif()

# slangc executable
if(NOT Vulkan_SLANGC_EXECUTABLE)
    set(Vulkan_SLANGC_EXECUTABLE ${Vulkan_GLSLC_EXECUTABLE})
    cmake_path(REPLACE_FILENAME Vulkan_SLANGC_EXECUTABLE "slangc")
endif()
if(NOT Vulkan_SLANGC_EXECUTABLE)
    message(FATAL_ERROR "slangc not found. Install Slang or the Vulkan SDK.")
endif()

## glfw for window handling
add_subdirectory(external/glfw)

# glm for math types
set(CMAKE_POLICY_VERSION_MINIMUM 3.5) # Quick fix: avoid cmake error on old versions. I should update glm instead.
add_subdirectory(external/glm)
unset(CMAKE_POLICY_VERSION_MINIMUM)


include_directories(external/glfw/include)
include_directories(external/glm)
include_directories(external/volk)
include_directories(external/vma)
include_directories(external)
include_directories(${Vulkan_INCLUDE_DIRS})

include_directories(${nebula_SOURCE_DIR}/src)


file(GLOB_RECURSE SOURCE_FILES
    "src/*.h"
    "src/*.cpp"
)

file(GLOB_RECURSE EXTERNAL_FILES
    "external/volk/volk.c"
    "external/volk/volk.h"
    "external/vma/vk_mem_alloc.h"
    "external/imgui/*.cpp"
    "external/imgui/*.h"
)

# Shader files
file(GLOB_RECURSE SHADER_FILES
    "shaders/*.slang"
)
set_source_files_properties(${SHADER_FILES} PROPERTIES HEADER_FILE_ONLY TRUE)



add_executable(nebula ${SOURCE_FILES} ${EXTERNAL_FILES} ${SHADER_FILES})
target_link_libraries(nebula glfw Threads::Threads)
target_compile_options(nebula PUBLIC ${COMPILE_OPTIONS})

# ThreadPool micro-benchmark, off by default
option(NEBULA_BUILD_BENCH "Build the ThreadPool benchmark" OFF)
if(NEBULA_BUILD_BENCH)
    # OpenMP is a contender in the benchmark only, never in nebula
    find_package(OpenMP)

    # bench_threadpool_aligned: same, with the pool's shared counters on their own cache lines
    foreach(bench bench_threadpool bench_threadpool_aligned)
        add_executable(${bench} bench/bench_threadpool.cpp bench/gltf_meshes.cpp src/ThreadPool.cpp src/Camera.cpp src/utils.cpp)
        target_link_libraries(${bench} Threads::Threads)
        target_compile_options(${bench} PRIVATE ${COMPILE_OPTIONS})
        # Let NEBULA_POOL_WORKERS, _SPIN_US and _GRAIN tune the pool, for the sweeps
        target_compile_definitions(${bench} PRIVATE NEBULA_POOL_TUNING_FROM_ENV)
        if(OpenMP_CXX_FOUND)
            target_link_libraries(${bench} OpenMP::OpenMP_CXX)
            target_compile_definitions(${bench} PRIVATE NEBULA_BENCH_OPENMP)
        endif()
    endforeach()
    target_compile_definitions(bench_threadpool_aligned PRIVATE NEBULA_POOL_ALIGN_COUNTERS)

    # How workers call the user's function; bench_threadpool uses the thunk
    foreach(variant stdfn:NEBULA_POOL_CALL_STD_FUNCTION peritem:NEBULA_POOL_CALL_PER_ITEM fnref:NEBULA_POOL_CALL_FUNCTION_REF)
        string(REPLACE ":" ";" parts ${variant})
        list(GET parts 0 suffix)
        list(GET parts 1 define)
        if(suffix STREQUAL "fnref")
            # std::function_ref is C++26: build it only where the library has it
            include(CheckCXXSourceCompiles)
            set(CMAKE_CXX_STANDARD 26) # The check compiles with this standard
            check_cxx_source_compiles("#include <functional>\nint main() { auto f = [] {}; std::function_ref<void()> r = f; r(); }" NEBULA_HAS_FUNCTION_REF)
            set(CMAKE_CXX_STANDARD 20)
            if(NOT NEBULA_HAS_FUNCTION_REF)
                message(STATUS "No std::function_ref: skipping bench_threadpool_fnref")
                continue()
            endif()
        endif()
        set(bench bench_threadpool_${suffix})
        add_executable(${bench} bench/bench_threadpool.cpp bench/gltf_meshes.cpp src/ThreadPool.cpp src/Camera.cpp src/utils.cpp)
        target_link_libraries(${bench} Threads::Threads)
        target_compile_options(${bench} PRIVATE ${COMPILE_OPTIONS})
        target_compile_definitions(${bench} PRIVATE NEBULA_POOL_TUNING_FROM_ENV ${define})
        if(suffix STREQUAL "fnref")
            set_target_properties(${bench} PROPERTIES CXX_STANDARD 26)
        endif()
    endforeach()

    # Correctness check for the pool, worth running under -fsanitize=thread too
    add_executable(stress_threadpool bench/stress_threadpool.cpp src/ThreadPool.cpp src/utils.cpp)
    target_link_libraries(stress_threadpool Threads::Threads)
    target_compile_options(stress_threadpool PRIVATE ${COMPILE_OPTIONS})
    target_compile_definitions(stress_threadpool PRIVATE NEBULA_POOL_TUNING_FROM_ENV)
endif()

# Bake absolute paths so they do not depend on cwd or build-dir layout.
file(TO_CMAKE_PATH "${CMAKE_SOURCE_DIR}/data" NEBULA_DATA_DIR)
file(TO_CMAKE_PATH "${CMAKE_CURRENT_BINARY_DIR}" NEBULA_SHADER_DIR)
target_compile_definitions(nebula PRIVATE
    "NEBULA_DATA_PATH=\"${NEBULA_DATA_DIR}/\""
    "NEBULA_SHADER_PATH=\"${NEBULA_SHADER_DIR}/\""
)
set(SHADER_SOURCE_DIR ${CMAKE_SOURCE_DIR}/shaders)
set(SPIRV_FILES)

macro(add_slang_shader SHADER_FILE)
    get_filename_component(SHADER_NAME ${SHADER_FILE} NAME_WE)
    set(COMPILE_ARGS)
    set(NAME_SUFFIX)
    foreach(DEF ${ARGN})
        list(APPEND COMPILE_ARGS -D${DEF}=1)
        set(NAME_SUFFIX "${NAME_SUFFIX}_${DEF}")
    endforeach()

    # SPIR-V is written next to the executable
    set(SHADER_BIN ${CMAKE_CURRENT_BINARY_DIR}/${SHADER_NAME}${NAME_SUFFIX}.spv)
    add_custom_command(
        OUTPUT ${SHADER_BIN}
        COMMAND ${Vulkan_SLANGC_EXECUTABLE}
            ${COMPILE_ARGS}
            -target spirv
            -profile spirv_1_3
            -matrix-layout-column-major
            -fvk-use-entrypoint-name
            -emit-spirv-directly
            -I ${SHADER_SOURCE_DIR}
            -o ${SHADER_BIN}
            ${SHADER_SOURCE_DIR}/${SHADER_FILE}
        DEPENDS
            ${SHADER_SOURCE_DIR}/${SHADER_FILE}
            ${SHADER_SOURCE_DIR}/structs.slang
            ${SHADER_SOURCE_DIR}/utils.slang
            ${SHADER_SOURCE_DIR}/lighting.slang
        COMMENT "slangc ${SHADER_FILE} ${ARGN}"
        VERBATIM
    )
    list(APPEND SPIRV_FILES ${SHADER_BIN})
endmacro()

add_slang_shader(basic.slang)
add_slang_shader(lit.slang)
add_slang_shader(lit.slang ALPHA_TEST)
add_slang_shader(depth.slang)
add_slang_shader(depth.slang ALPHA_TEST)
add_slang_shader(screen.slang)
add_slang_shader(sky.slang)
add_slang_shader(tonemap.slang)
add_slang_shader(passthrough.slang)
add_slang_shader(imgui.slang)
add_slang_shader(brdf.slang)
add_slang_shader(equirecCube.slang)

add_custom_target(shaders DEPENDS ${SPIRV_FILES})
add_dependencies(nebula shaders)
