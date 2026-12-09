import sys
import time 
from pathlib import Path
import laspy
import numpy as np

sys.path.append(str(Path(__file__).resolve().parent.parent / "build"))
import lidar_core
from io_georef import read_point_cloud, write_point_cloud

def classify_bare_earth(
        las: laspy.LasData, cell_size: float = 2.0, height_threshold: float = 0.5
) -> laspy.LasData:
    # Classifies bare-earth terrain points (ASPRS Class 2) using C++ morphological grid filtering
    points = np.column_stack((las.x, las.y, las.z)).astype(np.float64)

    start_time = time.perf_counter()
    classifications = np.asarray(
        lidar_core.classify_ground_points(points, cell_size, height_threshold),
        dtype=np.uint8,
    )
    elapsed = time.perf_counter() - start_time

    ground_count = int(np.sum(classifications == 2))
    non_ground_count = len(classifications) - ground_count

    print(f"\nC++ Ground Classification ({elapsed:.3f}s):")
    print(f"    Ground (Class 2):   {ground_count:,} ({ground_count / len(classifications) * 100:.2f}%)")
    print(f"    Non-Ground (Class 1): {non_ground_count:,} ({non_ground_count / len(classifications) * 100:.2f}%)")

    classified_las = laspy.LasData(las.header)
    classified_las.points = las.points
    classified_las.classification = classifications

    return classified_las

if __name__ == "__main__":
    input_path = Path("data/processed/02_denoised.laz")
    output_path = Path("data/processed/03_ground_classified.laz")

    denoised_las = read_point_cloud(input_path)
    ground_las = classify_bare_earth(denoised_las, cell_size=2.0, height_threshold=0.5)
    write_point_cloud(ground_las, output_path)
