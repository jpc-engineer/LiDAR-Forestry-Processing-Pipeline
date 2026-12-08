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

