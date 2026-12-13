from pathlib import Path
import laspy
import numpy as np
import rasterio
from rasterio.transform import from_origin
from scipy.interpolate import griddata
from scipy.ndimage import maximum_filter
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


if __name__ == "__main__":
    classified_las = read_point_cloud(Path("data/processed/03_ground_classified.laz"))
    generate_terrain_and_canopy_rasters(
        classified_las,
        output_dir=Path("data/processed"),
        resolution=1.0,
        epsg=7855,
    )

