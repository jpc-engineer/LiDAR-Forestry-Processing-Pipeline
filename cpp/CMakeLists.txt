cmake_minimum_required(VERSION 3.25)
project(lidar_core LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(Eigen3 REQUIRED)
find_package(PCL REQUIRED COMPONENTS common kdtree search)
find_package(pybind11 REQUIRED)

pybind11_add_module(lidar_core
    src/bindings.cpp
    src/filtering.cpp
)

target_include_directories(lidar_core PRIVATE
    include
    ${PCL_INCLUDE_DIRS}
)

target_link_libraries(lidar_core PRIVATE
    Eigen3::Eigen
    ${PCL_LIBRARIES}
)
