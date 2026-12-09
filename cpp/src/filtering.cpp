#include "filtering.hpp"
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/kdtree/kdtree_flann.h>
#include <cmath>
#include <numeric>
#include <algorithm>
#include <limits>

namespace lidar_core {

std::vector<uint8_t> compute_sor_inlier_mask(
    const Eigen::Ref<const Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>>& points,
    int k_neighbors,
    double std_multiplier
) {
    const size_t num_points = static_cast<size_t>(points.rows());
    std::vector<uint8_t> inlier_mask(num_points, 1);

    if (num_points <= static_cast<size_t>(k_neighbors)) {
        return inlier_mask;
    }

    // 1. Shift coordinates to local origin (first point) to preserve float32 precision in PCL
    const Eigen::RowVector3d origin = points.row(0);
    auto cloud = std::make_shared<pcl::PointCloud<pcl::PointXYZ>>();
    cloud->points.resize(num_points);

    for (size_t i = 0; i < num_points; ++i) {
        cloud->points[i].x = static_cast<float>(points(i, 0) - origin(0));
        cloud->points[i].y = static_cast<float>(points(i, 1) - origin(1));
        cloud->points[i].z = static_cast<float>(points(i, 2) - origin(2));
    }

    // 2. Build KD-Tree
    pcl::KdTreeFLANN<pcl::PointXYZ> kdtree;
    kdtree.setInputCloud(cloud);

    // 3. Compute mean distance to k nearest neighbors for each point
    std::vector<double> mean_distances(num_points, 0.0);
    std::vector<int> neighbor_indices(k_neighbors + 1);
    std::vector<float> neighbor_sq_dists(k_neighbors + 1);

    for (size_t i = 0; i < num_points; ++i) {
        int found = kdtree.nearestKSearch(cloud->points[i], k_neighbors + 1, neighbor_indices, neighbor_sq_dists);
        if (found > 1) {
            double dist_sum = 0.0;
            // Start at index 1 to skip the query point itself (distance = 0)
            for (int j = 1; j < found; ++j) {
                dist_sum += std::sqrt(static_cast<double>(neighbor_sq_dists[j]));
            }
            mean_distances[i] = dist_sum / static_cast<double>(found - 1);
        }
    }

    // 4. Compute global mean and standard deviation
    double sum = std::accumulate(mean_distances.begin(), mean_distances.end(), 0.0);
    double global_mean = sum / static_cast<double>(num_points);

    double sq_diff_sum = 0.0;
    for (double d : mean_distances) {
        double diff = d - global_mean;
        sq_diff_sum += diff * diff;
    }
    double std_dev = std::sqrt(sq_diff_sum / static_cast<double>(num_points));
    double distance_threshold = global_mean + (std_multiplier * std_dev);

    // 5. Flag outliers
    for (size_t i = 0; i < num_points; ++i) {
        if (mean_distances[i] > distance_threshold) {
            inlier_mask[i] = 0;
        }
    }

    return inlier_mask;
}

// Classify ground
std::vector<uint8_t> classify_ground_points(
    const Eigen::Ref<const Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>>& points,
    double cell_size,
    double height_threshold
) {
    const size_t num_points = static_cast<size_t>(points.rows());
    std::vector<uint8_t> classifications(num_points, 1); // Default: Class 1 (unassigned)
    if (num_points == 0) return classifications;

    // Compute spatial bounding box
    const double min_x = points.col(0).minCoeff();
    const double max_x = points.col(0).maxCoeff();
    const double min_y = points.col(1).minCoeff();
    const double max_y = points.col(1).maxCoeff();

    const int cols = static_cast<int>(std::floor((max_x - min_x) / cell_size)) + 1;
    const int rows = static_cast<int>(std::floor((max_y - min_y) / cell_size)) + 1;
    const double inf = std::numeric_limits<double>::infinity();

    // Find minimum z elevation in each grid cell (initial terrain seeds)
    Eigen::MatrixXd min_grid = Eigen::MatrixXd::Constant(rows, cols, inf);
    for (size_t i = 0; i < num_points; ++i) {
        int c = static_cast<int>(std::floor((points(i, 0) - min_x) / cell_size));
        int r = static_cast<int>(std::floor((points(i, 1) - min_y) / cell_size));
        if (points(i, 2) < min_grid(r, c)) {
            min_grid(r, c) = points(i, 2);
        }
    }
    // 3a. Morphological Erosion (3x3 min) to remove low vegetation clumps
    Eigen::MatrixXd eroded = min_grid;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            double local_min = inf;
            for (int dr = -1; dr <= 1; ++dr) {
                for (int dc = -1; dc <= 1; ++dc) {
                    int nr = r + dr, nc = c + dc;
                    if (nr >= 0 && nr < rows && nc >= 0 && nc < cols && min_grid(nr, nc) < inf) {
                        local_min = std::min(local_min, min_grid(nr, nc));
                    }
                }
            }
            eroded(r, c) = local_min;
        }
    }

    // 3b. Morphological Dilation (3x3 max) to restore sloped terrain elevation
    Eigen::MatrixXd ground_surface = eroded;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            double local_max = -inf;
            for (int dr = -1; dr <= 1; ++dr) {
                for (int dc = -1; dc <= 1; ++dc) {
                    int nr = r + dr, nc = c + dc;
                    if (nr >= 0 && nr < rows && nc >= 0 && nc < cols && eroded(nr, nc) < inf) {
                        local_max = std::max(local_max, eroded(nr, nc));
                    }
                }
            }
            if (local_max > -inf) {
                ground_surface(r, c) = local_max;
            }
        }
    }
    // Bilinear interpolation of the bare-earth surface to eliminate 2m grid stair-stepping
    for (size_t i = 0; i < num_points; ++i) {
        // Continuous grid coordinates relative to cell centers
        double gx = (points(i, 0) - min_x) / cell_size - 0.5;
        double gy = (points(i, 1) - min_y) / cell_size - 0.5;

        int c0 = std::max(0, std::min(cols - 1, static_cast<int>(std::floor(gx))));
        int r0 = std::max(0, std::min(rows - 1, static_cast<int>(std::floor(gy))));
        int c1 = std::min(cols - 1, c0 + 1);
        int r1 = std::min(rows - 1, r0 + 1);

        double wx = std::max(0.0, std::min(1.0, gx - c0));
        double wy = std::max(0.0, std::min(1.0, gy - r0));

        double z00 = ground_surface(r0, c0);
        double z10 = ground_surface(r0, c1);
        double z01 = ground_surface(r1, c0);
        double z11 = ground_surface(r1, c1);

        if (z00 < inf && z10 < inf && z01 < inf && z11 < inf) {
            double terrain_z = (1.0 - wy) * ((1.0 - wx) * z00 + wx * z10)
                             + wy * ((1.0 - wx) * z01 + wx * z11);
            if ((points(i, 2) - terrain_z) <= height_threshold) {
                classifications[i] = 2; // ASPRS Class 2: Ground
            }
        }
    }
    return classifications;
}

} // namespace lidar_core
