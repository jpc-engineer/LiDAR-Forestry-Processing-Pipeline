#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/stl.h>
#include "filtering.hpp"

namespace py = pybind11;

PYBIND11_MODULE(lidar_core, m) {
    m.doc() = "High Performance c++ LiDAR processing core";
    
    m.def(
        "compute_sor_inlier_mask",
        &lidar_core::compute_sor_inlier_mask,
        py::arg("points"),
        py::arg("k_neighbors") = 20,
        py::arg("std_multiplier") = 2.0,
        "Compute Statistical Outlier Removal (SOR) inlier mask using a C++ KD-Tree"
    );

    m.def(
        "classify_ground_points",
        &lidar_core::classify_ground_points,
        py::arg("points"),
        py::arg("cell_size") = 2.0,
        py::arg("height_threshold") = 0.5,
        "Classify bare-earth terrain points (ASPRS 2) using a morphological grid filter"
    );
}

