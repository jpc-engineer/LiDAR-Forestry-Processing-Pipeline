# Hybrid C++/Python Forestry LiDAR Processing Pipeline

An end-to-end geospatial and forestry LiDAR processing pipeline built with **C++17**, **pybind11**, **PCL**, **Eigen3**, and **Python**. Designed to transform raw airborne laser scanning (ALS) point clouds into bare-earth terrain models, canopy height rasters, individual tree inventories, and 3D triangulated surface meshes.

---

## Key Capabilities & Pipeline Architecture

The pipeline executes six modular stages driven by a single YAML configuration (`configs/default.yaml`):

1. **Ingestion & CRS Standardization (`python/io_georef.py`):**
   * Parses ASPRS LAS 1.4 (Point Format 6) telemetry, multi-return profiles, and projected Coordinate Reference Systems (`GDA2020 / MGA Zone 55`, `EPSG:7855`).
   * Strips existing classifications into an unclassified working copy to prevent data leakage and enable quantitative accuracy benchmarking.
2. **C++ KD-Tree Statistical Outlier Removal (`cpp/src/filtering.cpp`):**
   * Shifts global MGA coordinates (`~5,814,000 m`) to a local origin prior to `float32` KD-Tree construction (`pcl::KdTreeFLANN`) to preserve millimeter precision.
   * Filters atmospheric and multipath outliers using k-nearest neighbor distance distributions (μ + 2.5σ).
3. **C++ Morphological Grid Ground Filtering & Benchmarking (`cpp/src/filtering.cpp`, `python/ground_filtering.py`):**
   * Extracts bare-earth terrain (`ASPRS Class 2`) via 2D spatial grid seeding, morphological erosion/dilation opening, and bilinear surface interpolation to eliminate grid stair-stepping across sloped coastal terrain.
   * Evaluates Precision, Recall, and F1 score against vendor-classified ground truth via `scipy.spatial.cKDTree`.
4. **Georeferenced Raster Modeling (`python/canopy_modelling.py`):**
   * Generates 1.0 m resolution **Digital Terrain Model (DTM)**, **Digital Surface Model (DSM)**, and **Canopy Height Model (CHM = DSM - DTM)** GeoTIFFs with embedded `EPSG:7855` transforms.
5. **Individual Tree Detection & Crown Delineation (`python/canopy_modelling.py`):**
   * Detects treetop local maxima on a Gaussian-smoothed CHM and delineates individual tree crowns using marker-controlled watershed segmentation (`scipy.ndimage.watershed_ift`).
6. **3D Mesh Reconstruction (`python/mesh_reconstruction.py`):**
   * Reconstructs a bare-earth **Triangulated Irregular Network (TIN)** via 2.5D Delaunay triangulation and generates a height-colored **3D Canopy Surface Mesh** exported to `.ply` with local-origin vertex shifting to prevent GPU shader jitter.

---

## Benchmark Results (Sydenham Inlet, Victoria)

Tested on a 500 m × 500 m (25 ha) coastal forest airborne LiDAR tile sourced from **Geoscience Australia / ELVIS** (`GDA2020 / MGA Zone 55`):

| Pipeline Stage | Engine | Runtime | Key Output / Metric |
| :--- | :--- | :--- | :--- |
| **1. Raw Ingestion** | Python (`laspy`) | — | **3,860,914** points (LAS 1.4 Format 6) |
| **2. Statistical Outlier Removal** | C++17 (`PCL` + `Eigen`) | **9.27 s** | **3,748,153** inliers kept (97.08%), **112,761** outliers removed |
| **3. Ground Classification** | C++17 (`Eigen`) | **2.46 s** | **646,715** Class 2 ground points extracted |
| **4. DTM / DSM / CHM Rasters** | Python (`SciPy` + `rasterio`) | — | 1.0 m GeoTIFFs; Canopy Mean: **3.02 m**, Max: **12.01 m** |
| **5. Tree Crown Segmentation** | Python (`SciPy`) | — | **968** trees detected (**38.7 stems/ha**), Mean Height: **5.17 m** |
| **6. 3D Mesh Reconstruction** | Python (`Open3D` + `SciPy`) | — | Terrain TIN: **91,957** triangles; Canopy Mesh: **300,995** triangles |
| **Total End-to-End Execution** | **Hybrid C++ / Python** | **25.20 s** | Complete LAS, GeoTIFF, and PLY deliverables |

---

## Repository Structure

```text
lidar-forestry-pipeline/
├── configs/
│   └── default.yaml              # Pipeline paths, CRS, and algorithm thresholds
├── cpp/
│   ├── CMakeLists.txt            # CMake + Ninja build configuration
│   ├── include/
│   │   └── filtering.hpp         # C++ function declarations
│   └── src/
│       ├── bindings.cpp          # pybind11 zero-copy Eigen interface
│       └── filtering.cpp         # KD-Tree SOR & morphological ground filter
├── python/
│   ├── pipeline.py               # Unified CLI entry point
│   ├── io_georef.py              # LAS/LAZ I/O, telemetry inspection & CRS handling
│   ├── noise_filtering.py        # Python wrapper for C++ SOR
│   ├── ground_filtering.py       # Ground classifier & accuracy benchmark suite
│   ├── canopy_modelling.py       # DTM/DSM/CHM generation & watershed tree segmentation
│   └── mesh_reconstruction.py    # Delaunay terrain TIN & 3D canopy mesh export
├── data/
│   ├── raw/                      # Input ELVIS/NEON LAS/LAZ tiles (gitignored)
│   └── processed/                # Generated LAZ, GeoTIFF, and PLY outputs (gitignored)
└── environment.yml               # Conda-forge ARM64/x86_64 environment specification
```

---

## Installation & Quick Start

### 1. Create the Conda Environment
```bash
conda env create -f environment.yml
conda activate lidar-dev
```

*(Note if you're using macOS Apple Silicon: if NumPy and PCL link separate OpenMP runtimes, set `conda env config vars set KMP_DUPLICATE_LIB_OK=TRUE` inside the `lidar-dev` environment.)*

### 2. Compile the C++ Core (`lidar_core`)
```bash
cmake -S cpp -B build -G Ninja -DCMAKE_PREFIX_PATH=\$CONDA_PREFIX
cmake --build build
```

### 3. Run the End-to-End Pipeline
Place any `.las` or `.laz` tile in `data/raw/` and execute:
```bash
python python/pipeline.py --config configs/default.yaml
```

Optional CLI overrides:
```bash
python python/pipeline.py --input path/to/tile.laz --output-dir path/to/results
```

---


