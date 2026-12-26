cmake_minimum_required(VERSION 3.20)
project(ShowIncludes LANGUAGES C CXX)
include(../../../cmake/msvc_showincludes.cmake)

add_executable(probe main.cpp)
target_include_directories(probe PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
