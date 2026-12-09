import sys
import time 
from pathlib import Path
import laspy
import numpy as np
from scipy.spatial import cKDTree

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

# Evaluate ground classification results against ELVIS data
def evaluate_ground_accuracy(predicted_las: laspy.LasData, truth_path: Path) -> None:
    truth_las = laspy.read(str(truth_path))

    # Match denoised points back to their exact coordinates in the raw ground-truth cloud
    truth_coords = np.column_stack((truth_las.x, truth_las.y, truth_las.z))
    pred_coords = np.column_stack((predicted_las.x, predicted_las.y, predicted_las.z))

    tree = cKDTree(truth_coords)
    _, idx = tree.query(pred_coords, k=1)

    truth_is_ground = (truth_las.classification[idx] == 2)
    pred_is_ground = (predicted_las.classification == 2)

    tp = int(np.sum(truth_is_ground & pred_is_ground))
    fp = int(np.sum((~truth_is_ground) & pred_is_ground))
    fn = int(np.sum(truth_is_ground & (~pred_is_ground)))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    print("\nGround Classification Benchmark (vs ELVIS Ground Truth):")
    print(f"    Precision: {precision * 100:.2f}% (low false-ground contamination)")
    print(f"    Recall:     {recall * 100:.2f}% (bare-earth completeness)")
    print(f"    F1 Score: {f1 * 100:.2f}%")

if __name__ == "__main__":
    input_path = Path("data/processed/02_denoised.laz")
    output_path = Path("data/processed/03_ground_classified.laz")

    denoised_las = read_point_cloud(input_path)
    ground_las = classify_bare_earth(denoised_las, cell_size=2.0, height_threshold=0.25)
    write_point_cloud(ground_las, output_path)
    evaluate_ground_accuracy(ground_las, Path("data/raw/sydenham_inlet.laz"))
