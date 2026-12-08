import glob
from pathlib import Path
from typing import Tuple, Optional
import laspy
import numpy as np
from pyproj import CRS, Transformer

def read_point_cloud(file_path: Path) -> laspy.LasData:
    # Ingest LAZ file and log core header telemetry
    if not file_path.exists():
        raise FileNotFoundError(f"Point cloud not found: {file_path}")
    
    las = laspy.read(str(file_path))
    src_crs = las.header.parse_crs()

    print(f"Loaded:     {file_path.name}")
    print(f"Point Count:    {len(las.points):,}")
    print(f"LAS Version:    {las.header.version} (Format {las.header.point_format.id})")
    print(f"Source CRS:     {src_crs.name if src_crs else 'Undefined'}")
    print(
        f"Spatial Bounds: X[{las.header.x_min:.2f}, {las.header.x_max:.2f}], "
        f"Y[{las.header.y_min:.2f}, {las.header.y_max:.2f}], "
        f"Z[{las.header.z_min:.2f}, {las.header.z_max:.2f}]"
    )

    return las

def inspect_telemetry(las: laspy.LasData) -> None:
    # Print ASPRS classifcation counts and multi-return distribution
    classes, class_counts = np.unique(las.classification, return_counts=True)
    print("\nASPRS Classifications:")
    for cls, count in zip(classes, class_counts):
        print(f"    Class {cls:2d}: {count:,} points")

    first_returns = np.sum(las.return_number == 1)
    last_returns = np.sum(las.return_number == las.number_of_returns)
    print(f"\nReturn Profile: First={first_returns:,} | Last={last_returns:,}")

def write_point_cloud(
        las: laspy.LasData, output_path: Path, reset_classification: bool = False
) -> None:
    # writes LAZ file to disk
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if reset_classification:
        las.classification = np.ones(len(las.points), dtype=np.uint8)
    
    las.write(str(output_path))
    print(f"\nSaved:    {output_path} ({len(las.points):,} points)")

if __name__ == "__main__":
    raw_files = sorted(Path("data/raw").glob("*.la[sz]"))
    if not raw_files:
        raise FileNotFoundError("No .las or .laz files found in data/raw/")
    
    raw_las = read_point_cloud(raw_files[0])
    inspect_telemetry(raw_las)
    write_point_cloud(
        raw_las,
        Path("data/processed/01_unclassified_input.laz"),
        reset_classification=True,
    )
