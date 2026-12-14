import argparse
import time
from pathlib import Path
import numpy as np
import yaml

from io_georef import read_point_cloud, inspect_telemetry, write_point_cloud
from noise_filtering import remove_statistical_outliers
from ground_filtering import classify_bare_earth, evaluate_ground_accuracy
from canopy_modelling import generate_terrain_and_canopy_rasters, segment_individual_trees
from mesh_reconstruction import reconstruct_canopy_mesh, reconstruct_terrain_mesh

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="End-to-End Hybrid C++/Python Forestry LiDAR Processing Pipeline"
    )
    parser.add_argument(
        "-c", "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to YAML pipeline configuration file (default: configs/default.yaml)",
    )
    parser.add_argument(
        "-i", "--input",
        type=Path,
        default=None,
        help="Optional override for input raw LAS/LAZ file path",
    )
    parser.add_argument(
        "-o", "--output-dir",
        type=Path,
        default=None,
        help="Optional override for processed outputs directory",
    )
    return parser.parse_args()

def run_pipeline(config: dict, input_override: Path | None = None, output_override: Path | None = None) -> None:
    pipeline_start = time.perf_counter()

    input_path = input_override or Path(config["paths"]["input_laz"])
    output_dir = output_override or Path(config["paths"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    epsg = int(config["georeferencing"]["target_epsg"])

    print("=" * 64)
    print("  HYBRID C++/PYTHON FORESTRY LIDAR PIPELINE")
    print("=" * 64)

    # 1. Ingestion & Telemetry Inspection
    print("\n[1/6] Ingesting Raw Point Cloud & Inspecting Telemetry...")
    raw_las = read_point_cloud(input_path)
    inspect_telemetry(raw_las)

    standardized_path = output_dir / "01_unclassified_input.laz"
    write_point_cloud(
        raw_las,
        standardized_path,
        reset_classification=bool(config["georeferencing"]["reset_input_classifications"]),
    )

    # 2. C++ KD-Tree Statistical Outlier Removal
    print("\n[2/6] Running C++ KD-Tree Statistical Outlier Removal...")
    working_las = read_point_cloud(standardized_path)
    denoised_las = remove_statistical_outliers(
        working_las,
        k_neighbors=int(config["noise_filtering"]["k_neighbors"]),
        std_multiplier=float(config["noise_filtering"]["std_multiplier"]),
    )
    denoised_path = output_dir / "02_denoised.laz"
    write_point_cloud(denoised_las, denoised_path)

    # 3. C++ Morphological Grid Ground Classification & Benchmark
    print("\n[3/6] Classifying Bare-Earth Terrain (ASPRS Class 2)...")
    ground_las = classify_bare_earth(
        denoised_las,
        cell_size=float(config["ground_filtering"]["cell_size"]),
        height_threshold=float(config["ground_filtering"]["height_threshold"]),
    )
    ground_path = output_dir / "03_ground_classified.laz"
    write_point_cloud(ground_las, ground_path)

    if config["ground_filtering"].get("run_benchmark", False):
        evaluate_ground_accuracy(ground_las, input_path)

    # 4. Digital Terrain, Surface & Canopy Height Modeling
    print("\n[4/6] Generating 1m DTM, DSM, and Canopy Height Model (CHM)...")
    resolution = float(config["canopy_modeling"]["raster_resolution"])
    _, _, chm = generate_terrain_and_canopy_rasters(
        ground_las,
        output_dir=output_dir,
        resolution=resolution,
        epsg=epsg,
    )

    # 5. Individual Tree Detection & Watershed Crown Segmentation
    print("\n[5/6] Segmenting Individual Tree Crowns...")
    segment_individual_trees(
        chm=chm,
        output_dir=output_dir,
        resolution=resolution,
        min_tree_height=float(config["canopy_modeling"]["min_tree_height"]),
        min_crown_distance=int(config["canopy_modeling"]["min_crown_distance"]),
        epsg=epsg,
        min_x=float(np.floor(ground_las.header.x_min)),
        max_y=float(np.ceil(ground_las.header.y_max)),
    )

    # 6. 3D Terrain TIN & Canopy Surface Mesh Reconstruction
    print("\n[6/6] Reconstructing 3D Terrain & Canopy Meshes (.ply)...")
    ground_mask = (ground_las.classification == 2)
    origin_x = float(np.min(ground_las.x[ground_mask]))
    origin_y = float(np.min(ground_las.y[ground_mask]))

    reconstruct_terrain_mesh(
        ground_las,
        output_path=output_dir / "06_terrain_tin.ply",
        grid_step=float(config["mesh_reconstruction"]["terrain_grid_step"]),
    )
    reconstruct_canopy_mesh(
        dsm_path=output_dir / "04_dsm.tif",
        chm_path=output_dir / "04_chm.tif",
        crowns_path=output_dir / "05_tree_crowns.tif",
        output_path=output_dir / "07_canopy_mesh.ply",
        origin_x=origin_x,
        origin_y=origin_y,
    )

    total_elapsed = time.perf_counter() - pipeline_start
    print("\n" + "=" * 64)
    print(f"  PIPELINE COMPLETE in {total_elapsed:.2f}s -> Outputs in {output_dir}/")
    print("=" * 64)

if __name__ == "__main__":
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    run_pipeline(cfg, input_override=args.input, output_override=args.output_dir)

