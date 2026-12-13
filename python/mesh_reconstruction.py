from pathlib import Path
import laspy
import numpy as np
import open3d as o3d
from scipy.spatial import Delaunay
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

if __name__ == "__main__":
    classified_las = read_point_cloud(Path("data/processed/03_ground_classified.laz"))
    reconstruct_terrain_mesh(
        classified_las,
        output_path=Path("data/processed/06_terrain_tin.ply"),
        grid_step=2.0,
    )
