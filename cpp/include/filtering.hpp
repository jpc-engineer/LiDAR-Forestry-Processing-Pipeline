#pragma once

#include <Eigen/Dense>
#include <cstdint>
#include <vector>

namespace lidar_core {
    // Identifies inlier points using SOR
    // Returns boolean mask (1 = keep inlier, 0 = remove outlier)
    std::vector<uint8_t> compute_sor_inlier_mask(
        const Eigen::Ref<const Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>>& points,
        int k_neighbors = 20,
        double std_multiplier = 2.0
    );
}
