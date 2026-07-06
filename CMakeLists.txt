cmake_minimum_required(VERSION 3.14)

project(bfgs
  VERSION 0.1.0
  DESCRIPTION "Header-only BFGS implementation"
  LANGUAGES CXX
)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
  set(BFGS_TOP_LEVEL ON)
else()
  set(BFGS_TOP_LEVEL OFF)
endif()

option(BFGS_BUILD_EXAMPLES "Build the examples target for the library" ${BFGS_TOP_LEVEL})
option(BFGS_BUILD_STAN_EXAMPLES "Build the Stan examples target for the library" OFF)
if (BFGS_BUILD_STAN_EXAMPLES)
  option(BFGS_BUILD_STAN "Build Stan example with BridgeStan" ON)
endif()
option(BFGS_BUILD_TESTS "Build the test targets for the library" OFF)
option(BFGS_FETCH_EIGEN "Fetch Eigen with Git if Eigen3::Eigen is not available" ON)

if (CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Werror)
endif()

include(FetchContent)

## Eigen dependency
if(NOT TARGET Eigen3::Eigen)
  find_package(Eigen3 CONFIG QUIET)
endif()

if(NOT TARGET Eigen3::Eigen)
  if(BFGS_FETCH_EIGEN)
    find_package(Git REQUIRED)

    # where to put Eigen
    set(EIGEN_SRC_DIR "${CMAKE_BINARY_DIR}/_deps/eigen")
    set(EIGEN_TAG 5.0)
    # only clone on first configure
    if(NOT EXISTS "${EIGEN_SRC_DIR}/Eigen")
      message(STATUS "Cloning Eigen ${EIGEN_TAG}…")
      # this is working around an issue with Eigen that may no longer be an issue
      execute_process(
        COMMAND ${GIT_EXECUTABLE} clone --branch ${EIGEN_TAG} --depth 1 -- https://gitlab.com/libeigen/eigen.git ${EIGEN_SRC_DIR}
        RESULT_VARIABLE _git_result
      )
      if(NOT _git_result EQUAL 0)
        message(FATAL_ERROR "Git clone of Eigen failed")
      endif()
    endif()

    # now expose it as a pure‐header interface target
    add_library(Eigen3::Eigen INTERFACE IMPORTED)
    target_include_directories(Eigen3::Eigen INTERFACE "${EIGEN_SRC_DIR}")
  else()
    message(FATAL_ERROR "Eigen3::Eigen not found and BFGS_FETCH_EIGEN is OFF")
  endif()
endif()

## BridgeStan
if(BFGS_BUILD_STAN_EXAMPLES)
    FetchContent_Declare(
            bridgestan
            GIT_REPOSITORY https://github.com/roualdes/bridgestan.git
            GIT_TAG v2.8.0
    )
    FetchContent_MakeAvailable(bridgestan)

    add_library(BridgeStan::BridgeStan INTERFACE IMPORTED)
    target_include_directories(BridgeStan::BridgeStan INTERFACE
      "${CMAKE_BINARY_DIR}/_deps/bridgestan-src/src"
    )
endif()


## Windows patches
if(WIN32 AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  add_link_options(-static-libgcc -static-libstdc++ -static -lpthread)
endif()


## Make BFGS library
add_library(bfgs INTERFACE)
add_library(bfgs::bfgs ALIAS bfgs)
target_compile_features(bfgs INTERFACE cxx_std_20)
target_include_directories(bfgs INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>  # for builds
)
target_link_libraries(bfgs INTERFACE Eigen3::Eigen)


## Examples
if (BFGS_BUILD_EXAMPLES)
  add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/examples")
endif()


## Tests
if (BFGS_BUILD_TESTS)
   option(BFGS_FETCH_GTEST "Fetch GoogleTest with CMake if it is not installed" ON)
endif()

if(BFGS_BUILD_TESTS)
    enable_testing()
    find_package(GTest QUIET)

    if(NOT TARGET GTest::gtest_main AND BFGS_FETCH_GTEST)
        include(FetchContent)
        set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
        FetchContent_Declare(
            googletest
            URL https://github.com/google/googletest/archive/refs/tags/v1.14.0.zip
            DOWNLOAD_EXTRACT_TIMESTAMP TRUE
        )
        FetchContent_MakeAvailable(googletest)
    endif()

    set(BFGS_GTEST_MAIN_TARGET "")
    if(TARGET GTest::gtest_main)
        set(BFGS_GTEST_MAIN_TARGET GTest::gtest_main)
    elseif(TARGET GTest::Main)
        set(BFGS_GTEST_MAIN_TARGET GTest::Main)
    endif()

    if(BFGS_GTEST_MAIN_TARGET)
        add_executable(bfgs_tests tests/test_bfgs.cpp)
        target_link_libraries(bfgs_tests PRIVATE bfgs ${BFGS_GTEST_MAIN_TARGET})
        include(GoogleTest)
        gtest_discover_tests(bfgs_tests)
    else()
        message(WARNING "GoogleTest was not found. Install GTest, or configure with -DBFGS_FETCH_GTEST=ON.")
    endif()
endif()


## Format
file(GLOB_RECURSE ALL_SOURCE_FILES
  "${CMAKE_CURRENT_SOURCE_DIR}/include/*.hpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/examples/*.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/examples/*.hpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/*.cpp"
)

find_program(CLANG_FORMAT clang-format)

if (CLANG_FORMAT)
  add_custom_target(
    format
    COMMAND ${CLANG_FORMAT}
      -i
      -style=file
      ${ALL_SOURCE_FILES}
    COMMENT "Running clang-format on source files"
  )
else()
  message(WARNING "clang-format not found. 'format' target will not be available.")
endif()
