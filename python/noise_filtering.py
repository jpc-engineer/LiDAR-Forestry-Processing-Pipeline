import sys
import time 
from pathlib import Path
import laspy
import numpy as np

# Add C++ build directory to python path so lidar_core can be imported
sys.path.append(str(Path(__file__).resolve().parent.parent / "build"))
import lidar_core
from io_georef import read_point_cloud, write_point_cloud

def remove_statistical_outliers(
        las: laspy.LasData, k_neighbors: int = 20, std_multiplier: float = 2.5
) -> laspy.LasData:
    # Filters atmospheric and multipath noise point using the C++ KDTree SOR
    points = np.column_stack((las.x, las.y, las.z)).astype(np.float64)
    start_time = time.perf_counter()
    inlier_mask = np.asarray(
        lidar_core.compute_sor_inlier_mask(points, k_neighbors, std_multiplier),
        dtype=bool,
    )
    elapsed = time.perf_counter() - start_time

    total_pts = len(las.points)
    inlier_count = int(np.sum(inlier_mask))
    outlier_count = total_pts - inlier_count

    print(f"\nSOR Filtering (C++): ({elapsed:.2f}s):")
    print(f"    inliers kept: {inlier_count:,} ({inlier_count / total_pts * 100:.2f}%)")
    print(f"    outliers removed: {outlier_count:,} ({outlier_count / total_pts * 100:.2f}%)")

    # Subset the LAS point record array using the boolean mask
    filtered_las = laspy.LasData(las.header)
    filtered_las.points = las.points[inlier_mask]
    return filtered_las

if __name__ == "__main__":
    input_path = Path("data/processed/01_unclassified_input.laz")
    output_path = Path("data/processed/02_denoised.laz")

    las_data = read_point_cloud(input_path)
    denoised_las = remove_statistical_outliers(las_data, k_neighbors=20, std_multiplier=2.5)
    write_point_cloud(denoised_las, output_path)
