#include "filtering.hpp"
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/kdtree/kdtree_flann.h>
#include <cmath>
#include <numeric>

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

} // namespace lidar_core
