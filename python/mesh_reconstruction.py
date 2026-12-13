from pathlib import Path
import laspy
import numpy as np
import open3d as o3d
from scipy.spatial import Delaunay
import rasterio
from io_georef import read_point_cloud

def reconstruct_terrain_mesh(
        las: laspy.LasData,
        output_path: Path,
        grid_step: float = 2.0,
) -> o3d.geometry.TriangleMesh:
    # Reconstructs a 3D Delaunay TIN mesh of the bare-earth terrain (ASPRS class 2)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ground_mask = (las.classification == 2)
    gx = np.array(las.x[ground_mask])
    gy = np.array(las.y[ground_mask])
    gz = np.array(las.z[ground_mask])

    # 1. shift coordinated to local tile origin (0, 0) so 3D viewers dont jitter
    origin_x, origin_y = np.min(gx), np.min(gy)
    gx_local = gx - origin_x
    gy_local = gy - origin_y

    # 2. Voxel/grid subsample ground points to create a clean, uniform TIN vertex set
    ix = np.floor(gx_local / grid_step).astype(int)
    iy = np.floor(gy_local / grid_step).astype(int)
    _, unique_indices = np.unique(np.column_stack((ix, iy)), axis=0, return_index=True)

    vertices = np.column_stack((gx_local[unique_indices], gy_local[unique_indices], gz[unique_indices]))
    
    # 2.5D Delaunay Triangulation in XY plane
    print(f"Triangulating {len(vertices):,} bare-earth TIN vertices...")
    tri = Delaunay(vertices[:, :2])

    # 4. Build open3d TriangleMesh with vertex normals and elevation shading
    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(vertices)
    mesh.triangles = o3d.utility.Vector3iVector(tri.simplices)
    mesh.compute_vertex_normals()

    # apply subtle earth-tone height gradient (low-water edge -> higher coastal ridge)
    z_norm = (vertices[:, 2] - np.min(vertices[:, 2])) / max(np.ptp(vertices[:, 2]), 1e-6)
    colors = np.column_stack((0.35 + 0.35 * z_norm, 0.28 + 0.30 * z_norm, 0.20 + 0.15 * z_norm))
    mesh.vertex_colors = o3d.utility.Vector3dVector(colors)

    o3d.io.write_triangle_mesh(str(output_path), mesh)
    print(f"Exported Terrain TIN Mesh: {output_path} ({len(tri.simplices):,} triangles)")
    return mesh

def reconstruct_canopy_mesh(
        dsm_path: Path,
        chm_path: Path,
        crowns_path: Path,
        output_path: Path,
        origin_x: float,
        origin_y: float,
) -> o3d.geometry.TriangleMesh:
    # Reconstructs a 3D triangulated canopy surface mesh from segmented tree crowns
    with rasterio.open(dsm_path) as dsm_src, rasterio.open(chm_path) as chm_src, rasterio.open(crowns_path) as crw_src:
        dsm = dsm_src.read(1)
        chm = chm_src.read(1)
        crowns = crw_src.read(1)
        transform = dsm_src.transform
    
    rows, cols = dsm.shape

    # Build pixel center coordinates shifted to local origin (0,0)
    col_idx, row_idx = np.meshgrid(np.arange(cols), np.arange(rows))
    xs = transform.c + (col_idx + 0.5) * transform.a - origin_x
    ys = transform.f + (row_idx + 0.5) * transform.e - origin_y

    # Create full grid triangulation and keep only triangles belonging to segmented tree crowns
    vertices = np.column_stack((xs.ravel(), ys.ravel(), dsm.ravel())).astype(np.float64)
    is_canopy = (crowns.ravel() > 0)

    triangles = []
    for r in range(rows - 1):
        for c in range(cols - 1):
            v00 = r * cols + c
            v10 = v00 + 1
            v01 = (r + 1) * cols + c
            v11 = v01 + 1

            # keep triangles where all 3 vertices belong to a detected tree crown
            if is_canopy[v00] and is_canopy[v10] and is_canopy[v01]:
                triangles.append([v00, v01, v10])
            if is_canopy[v10] and is_canopy[v01] and is_canopy[v11]:
                triangles.append([v10, v01, v11])

    triangles_arr = np.asarray(triangles, dtype=np.int32)

    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(vertices)
    mesh.triangles = o3d.utility.Vector3iVector(triangles_arr)

    # color canopy vertices from deep forest green (2m) to bright canopy tops (12m)
    chm_flat = chm.ravel()
    h_norm = np.clip((chm_flat - 2.0) / max(float(np.max(chm_flat)) - 2.0, 1e-6), 0.0, 1.0)
    colors = np.column_stack((0.10 + 0.35 * h_norm, 0.35 + 0.50 * h_norm, 0.12 + 0.10 * h_norm))
    mesh.vertex_colors = o3d.utility.Vector3dVector(colors)

    # prune unreferenced non canopy ground vertices so file stays compact
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()

    o3d.io.write_triangle_mesh(str(output_path), mesh)
    print(f"Exported Canopy Surface Mesh: {output_path} ({len(mesh.triangles):,} triangles)")
    return mesh

if __name__ == "__main__":
    classified_las = read_point_cloud(Path("data/processed/03_ground_classified.laz"))
    ground_mask = (classified_las.classification == 2)
    origin_x = float(np.min(classified_las.x[ground_mask]))
    origin_y = float(np.min(classified_las.y[ground_mask]))

    reconstruct_terrain_mesh(
        classified_las,
        output_path=Path("data/processed/06_terrain_tin.ply"),
        grid_step=2.0,
    )

    reconstruct_canopy_mesh(
        dsm_path=Path("data/processed/04_dsm.tif"),
        chm_path=Path("data/processed/04_chm.tif"),
        crowns_path=Path("data/processed/05_tree_crowns.tif"),
        output_path=Path("data/processed/07_canopy_mesh.ply"),
        origin_x=origin_x,
        origin_y=origin_y,
    )
