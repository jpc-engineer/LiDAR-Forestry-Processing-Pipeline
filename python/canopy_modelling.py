from pathlib import Path
import laspy
import numpy as np
import rasterio
from rasterio.transform import from_origin
from scipy.interpolate import griddata
from scipy.ndimage import maximum_filter, gaussian_filter, watershed_ift

from io_georef import read_point_cloud

def generate_terrain_and_canopy_rasters(
        las: laspy.LasData,
        output_dir: Path,
        resolution: float = 1.0,
        epsg: int = 7855,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Generates georeferenced DTM, DSM, and CHM GEOTIFF rasters at the specified resolution (m)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Define aligned 1m raster grid covering the tile bounds
    min_x, max_x = np.floor(las.header.x_min), np.ceil(las.header.x_max)
    min_y, max_y = np.floor(las.header.y_min), np.ceil(las.header.y_max)

    cols = int((max_x - min_x) / resolution)
    rows = int((max_y - min_y) / resolution)

    grid_x, grid_y = np.meshgrid(
        min_x + (np.arange(cols) + 0.5) * resolution,
        max_y - (np.arange(rows) + 0.5) * resolution,
    )

    # Digital terrain model: Interpolate bare-earth surface from class2 points
    ground_mask = (las.classification == 2)
    gx, gy, gz = np.array(las.x[ground_mask]), np.array(las.y[ground_mask]), np.array(las.z[ground_mask])

    print(f"Interpolating {resolution}m DTM from {len(gz):,} ground points..")
    dtm = griddata((gx, gy), gz, (grid_x, grid_y), method="linear")

    # Fill any edge NANs using nearest neighbor extrapolation
    nan_mask = np.isnan(dtm)
    if np.any(nan_mask):
        dtm[nan_mask] = griddata((gx, gy), gz, (grid_x, grid_y), method="nearest")[nan_mask]

    # Digital surface model: Maximum Z elevation per 1m pixel
    print(f"Computing {resolution}m DSM from {len(las.points):,} total points..")
    px_col = np.clip(((np.array(las.x) - min_x) / resolution).astype(int), 0, cols - 1)
    px_row = np.clip(((max_y - np.array(las.y)) / resolution).astype(int), 0, rows - 1)

    dsm = np.full((rows, cols), -np.inf, dtype=np.float64)
    np.maximum.at(dsm, (px_row, px_col), np.array(las.z))
    # Where no canopy/points fell in a pixel, fall back to bare-earth dtm elevation
    empty_pixels = np.isinf(dsm)
    dsm[empty_pixels] = dtm[empty_pixels]

    # Canopy height model: True vegetation height above terrain
    chm = np.maximum(0.0, dsm - dtm)
    # Light 3x3 morphological closing to fill tiny laser gaps inside tree crowns
    chm = maximum_filter(chm, size=3)

    print(f"CHM Height Stats: Min={np.min(chm):.2f}m | Mean={np.mean(chm):.2f}m | Max={np.max(chm):.2f}m")

    # Export georeferenced GeoTIFFs
    transform = from_origin(min_x, max_y, resolution, resolution)
    profile = {
        "driver": "GTiff",
        "height": rows,
        "width": cols,
        "count": 1,
        "dtype": "float32",
        "crs": f"EPSG:{epsg}",
        "transform": transform,
        "compress": "lzw",
    }

    for name, array in [("04_dtm.tif", dtm), ("04_dsm.tif", dsm), ("04_chm.tif", chm)]:
        out_file = output_dir / name
        with rasterio.open(out_file, 'w', **profile) as dst:
            dst.write(array.astype(np.float32), 1)
        print(f"Exported: {out_file}")

    return dtm, dsm, chm

def segment_individual_trees(
    chm: np.ndarray,
    output_dir: Path,
    resolution: float = 1.0,
    min_tree_height: float = 2.0,
    min_crown_distance: int = 3,
    epsg: int = 7855,
    min_x: float = 0.0,
    max_y: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Detects treetops via local maxima and delineates individual crowns via watershed segmentation."""
    # 1. Smooth CHM to prevent false double-peaks on wide eucalyptus/banksia crowns
    chm_smooth = gaussian_filter(chm, sigma=1.0)

    # 2. Detect treetop local maxima using a circular/square neighborhood window
    window_size = 2 * min_crown_distance + 1
    local_max = (chm_smooth == maximum_filter(chm_smooth, size=window_size))
    treetop_mask = local_max & (chm_smooth >= min_tree_height)
    treetop_coords = np.argwhere(treetop_mask)

    # 3. Create unique integer markers for each detected treetop (0 = unlabeled background)
    markers = np.zeros_like(chm, dtype=np.int32)
    for tree_id, (r, c) in enumerate(treetop_coords, start=1):
        markers[r, c] = tree_id

    # 4. Run marker-controlled watershed on inverted uint16 elevation surface
    # Scale inverted CHM to [0, 65535] for scipy.ndimage.watershed_ift
    max_h = max(float(np.max(chm_smooth)), 1.0)
    cost_surface = np.clip((1.0 - (chm_smooth / max_h)) * 65534, 0, 65534).astype(np.uint16)
    crown_labels = watershed_ift(cost_surface, markers)

    # Mask out non-canopy pixels below min_tree_height
    crown_labels[chm < min_tree_height] = 0

    num_trees = len(treetop_coords)
    treetop_heights = chm[treetop_coords[:, 0], treetop_coords[:, 1]] if num_trees > 0 else np.array([0.0])

    print(f"\nIndividual Tree Segmentation:")
    print(f"  Trees Detected:   {num_trees:,} (stem density: {num_trees / 25.0:.1f} trees/ha)")
    print(f"  Mean Tree Height: {np.mean(treetop_heights):.2f}m | Max: {np.max(treetop_heights):.2f}m")

    # 5. Export georeferenced crown-label raster
    out_file = output_dir / "05_tree_crowns.tif"
    transform = from_origin(min_x, max_y, resolution, resolution)
    with rasterio.open(
        out_file,
        "w",
        driver="GTiff",
        height=crown_labels.shape[0],
        width=crown_labels.shape[1],
        count=1,
        dtype="int32",
        crs=f"EPSG:{epsg}",
        transform=transform,
        compress="lzw",
    ) as dst:
        dst.write(crown_labels.astype(np.int32), 1)
    print(f"Exported: {out_file}")

    return crown_labels, treetop_coords

if __name__ == "__main__":
    classified_las = read_point_cloud(Path("data/processed/03_ground_classified.laz"))
    dtm, dsm, chm = generate_terrain_and_canopy_rasters(
        classified_las,
        output_dir=Path("data/processed"),
        resolution=1.0,
        epsg=7855,
    )

    segment_individual_trees(
        chm=chm,
        output_dir=Path("data/processed"),
        resolution=1.0,
        min_tree_height=2.0,
        min_crown_distance=3,
        epsg=7855,
        min_x=np.floor(classified_las.header.x_min),
        max_y=np.ceil(classified_las.header.y_max),
    )
