cmake_minimum_required(VERSION 3.18)
project(sumire_glide_runtime LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CORE_SOURCES
    src/features.cpp
    src/sgm_tcn.cpp
    src/slm_decoder.cpp
    src/english_decoder.cpp
)

if(ANDROID)
    add_library(sumire_glide SHARED
        ${CORE_SOURCES}
        src/jni_bridge.cpp
    )
    target_include_directories(sumire_glide PUBLIC include)
    target_compile_options(sumire_glide PRIVATE
        -O3
        -fno-fast-math
        -fvisibility=hidden
        -ffile-prefix-map=${CMAKE_CURRENT_SOURCE_DIR}=.
        -Wall
        -Wextra
    )
    target_link_options(sumire_glide PRIVATE -Wl,--build-id=sha1)
    target_link_libraries(sumire_glide PRIVATE log)
else()
    add_library(sumire_glide_core STATIC ${CORE_SOURCES})
    target_include_directories(sumire_glide_core PUBLIC include)
    target_compile_options(sumire_glide_core PRIVATE -O3 -fno-fast-math -Wall -Wextra)

    add_executable(test_cpp_parity tests/test_cpp_parity.cpp)
    target_link_libraries(test_cpp_parity PRIVATE sumire_glide_core)
    target_compile_options(test_cpp_parity PRIVATE -O3 -fno-fast-math -Wall -Wextra)

    add_executable(eval_cpp_model tests/eval_cpp_model.cpp)
    target_link_libraries(eval_cpp_model PRIVATE sumire_glide_core)
    target_compile_options(eval_cpp_model PRIVATE -O3 -fno-fast-math -Wall -Wextra)

    add_library(sumire_glide_demo SHARED src/c_api.cpp)
    target_link_libraries(sumire_glide_demo PRIVATE sumire_glide_core)
    target_compile_options(sumire_glide_demo PRIVATE -O3 -fno-fast-math -Wall -Wextra)
endif()
