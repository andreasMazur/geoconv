from geoconv.preprocessing.bc.bc_utils import polar_to_cart
from geoconv.preprocessing.dgpc.wrapper import pickable_dgpc
from geoconv.preprocessing.fmm.wrapper import pickable_fmm
from geoconv.preprocessing.hdm.wrapper import pickable_hdm
from geoconv.preprocessing.tp.wrapper import pickable_tp
from geoconv.preprocessing.tp.angles import compute_angles_for_distances
from geoconv.utils.misc import chunkify, update_disk_arr

from concurrent.futures import ProcessPoolExecutor
from tqdm import tqdm

import numpy as np
import trimesh


def compute_chart_radius_statistics(charts, chunks=1, charts_are_in_cart=False):
    """For a given set of charts, computes their radii statistics.

    Parameters
    ----------
    charts: np.ndarray
        The N x N x 2 array of charts, whose statistics shall be computed. Importantly, the radial coordinates need to
        be given in the first dimension. If Cartesian coordinates are used, set 'charts_are_in_cart' to 'True'.
        Alternatively, N x N arrays of radial distances can also be used.
    chunks: int
        The number of chunks the charts are divided into during statistics computation. If charts are provided
        as memory-mapped array, radius computation only loads a subset of required charts into RAM which is beneficial
        especially for meshes with a lot of vertices.
    charts_are_in_cart: bool
        In case the charts use Cartesian coordinates, set this to 'True'.
    """
    # 'charts': List[(subset, n_vertices, 2)] | List[(subset, n_vertices)]
    charts = chunkify(charts, chunks=chunks)

    chart_radii = []
    for subset_of_charts in charts:
        # Compute radial coordinates
        if charts_are_in_cart:
            # 'charts': List[(subset, n_vertices)]  <- if no chunking, subset = n_vertices => huge array in RAM
            subset_of_charts = [np.linalg.norm(chart, axis=-1) for chart in subset_of_charts]
        else:
            # 'charts': List[(subset, n_vertices)]
            subset_of_charts = [chart[..., 0] for chart in subset_of_charts]

        # Compute chart radii (maximal radial coordinates < np.inf)
        # Adds arrays of shape (subset, ) to 'chart_radii' list
        chart_radii.append(np.array([distances[distances != np.inf].max() for distances in subset_of_charts]))

    # 'chart_radii': (n_vertices, )
    chart_radii = np.concatenate(chart_radii)

    # Return statistics
    return {
        "chart_radii": chart_radii,
        "max_chart_radius": chart_radii.max(),
        "min_chart_radius": chart_radii.min(),
        "avg_chart_radius": chart_radii.mean(),
        "std_chart_radius": chart_radii.std(),
        "median_chart_radius": np.median(chart_radii)
    }


def calculate_local_charts(triangle_mesh,
                           method="hdm",
                           processes=1,
                           max_radius=np.inf,
                           compute_angles=True,
                           chart_indices=None,
                           in_cartesian=False,
                           chunks=1,
                           charts_path="",
                           timeout=60):
    """Calculates local charts on triangle meshes.

    Parameters
    ----------
    triangle_mesh: trimesh.Trimesh
        The triangle mesh to compute distances on.
    method: str
        Either "hdm" (heat diffusion for distance calc.) or "fmm" (fast marching method). Defaults to "hdm".
    processes: int
        The number of processes to use for parallel computation.
    max_radius: float
        The maximum radius for a local chart.
    compute_angles: bool
        Whether to calculate angles.
    chart_indices: np.ndarray | None
        The indices of origin vertices around which charts are computed. If 'None', all origin vertices are used.
    in_cartesian: bool
        Whether the returned coordinates should be in Cartesian. If 'False', returned coordinates are in geodesic
        polar form.
    chunks: int
        The number of chunks the triangle mesh is divided into during chart-computation.
    charts_path: str
        Provide a string in case intermediate coordinates for subsets of chart should be stored on the disk instead
        of in the RAM.
    timeout: int
        The time in seconds to wait for a sub-process to finish.

    Returns
    -------
    np.ndarray | None:
        The computed local charts. Returns 'None' in case chunks are stored on disk instead of RAM.
    """
    assert processes > 0, "Number of processes must be greater than 0."
    assert method in ["hdm", "fmm", "dgpc", "tp"], (
        "Choose either 'hdm', 'fmm', 'dgpc' or 'tp' as distance calculation method."
    )

    # Divide indices into subsets for which the solver should calculate distances in parallel
    n_vertices = triangle_mesh.vertices.shape[0]
    all_vertex_indices = np.arange(n_vertices) if chart_indices is None else chart_indices
    all_vertex_indices = chunkify(arr=all_vertex_indices, chunks=chunks)

    # Compute geodesic distances and angles per chunk
    chart_list = []
    for chunk_idx, idx_subset in enumerate(all_vertex_indices):
        # Split vertex indices onto processes
        process_chunks = chunkify(idx_subset, chunks=processes)

        # ProcessPoolExecutor raises 'BrokenProcessPool' if a worker exits abruptly
        # (for example, when the OS kills it for excessive memory use)
        with ProcessPoolExecutor(max_workers=processes) as p:
            # Choose method
            if method == "hdm":
                method_fn = pickable_hdm
                arg_list = [(p_subset, triangle_mesh.vertices, triangle_mesh.faces) for p_subset in process_chunks]
            elif method == "fmm":
                method_fn = pickable_fmm
                arg_list = [(p_subset, triangle_mesh.vertices, triangle_mesh.faces) for p_subset in process_chunks]
            elif method == "dgpc":
                method_fn = pickable_dgpc
                arg_list = [
                    (p_subset, triangle_mesh.vertices, triangle_mesh.faces, max_radius) for p_subset in process_chunks
                ]
            elif method == "tp":
                method_fn = pickable_tp
                arg_list = [(p_subset, triangle_mesh.vertices, max_radius) for p_subset in process_chunks]
            else:
                raise ValueError(f"Unknown method for calculating geodesic distances: '{method}'.")

            # Initiate parallel computation
            futures = [p.submit(method_fn, *args) for args in arg_list]

            # Gather results
            chunk_coordinates = [
                future.result(timeout=timeout)
                for future in tqdm(
                    futures,
                    total=len(futures),
                    postfix=f"Computing local charts using '{method}' for chunk {chunk_idx+1}/{chunks}"
                )
            ]

        # Convert chunk distances to array
        chunk_coordinates = np.concatenate(chunk_coordinates, axis=0)

        # Truncate distances at max radius (DGPC and TP immediately return angles here, FMM and HDM don't)
        if method in ["dgpc", "tp"]:
            # Set distances > max_radius to np.inf and their angles to -1.
            chunk_coordinates[chunk_coordinates[..., 0] > max_radius, 0] = np.inf
            chunk_coordinates[chunk_coordinates[..., 0] > max_radius, 1] = -1.
        else:
            chunk_coordinates[chunk_coordinates > max_radius] = np.inf

        # Compute or remove angles (depending on selected charting algorithm and function arguments)
        if compute_angles and method not in ["dgpc", "tp"]:
            # Compute angles using tangent plane projections
            chunk_angles = compute_angles_for_distances(triangle_mesh, chunk_coordinates, chart_indices=idx_subset)

            # Combine distances and angles to local charts
            chunk_coordinates = np.stack([chunk_coordinates, chunk_angles], axis=-1)
        elif not compute_angles and method in ["dgpc", "tp"]:
            # DGPC/TP-algorithm returns both radial- and angular coordinates.
            # Thus, if user expects only distances, we extract them here.
            chunk_coordinates = chunk_coordinates[..., 0]

        # Convert to Cartesian coordinates
        if in_cartesian and compute_angles:
            chunk_coordinates = polar_to_cart(chunk_coordinates[..., 1], chunk_coordinates[..., 0])
        elif in_cartesian and not compute_angles:
            raise ValueError(
                "If you require Cartesian coordinates, you also have to compute angles by setting "
                "'compute_angles = True'."
            )

        # Remember charts
        if len(charts_path) > 0:
            update_disk_arr(charts_path, arr_to_add=chunk_coordinates)
        else:
            chart_list.append(chunk_coordinates)

    # Return all charts. If too large for RAM, use memory-mapped array
    if len(charts_path) == 0:
        return np.concatenate(chart_list, axis=0)
    else:
        return np.load(charts_path, mmap_mode="r")


def normalize_shape(triangle_mesh, method="hdm", processes=1):
    """Normalizes mesh by scaling its geodesic diameter to one and moving its point of mass to zero.

    Parameters
    ----------
    triangle_mesh: trimesh.Trimesh
        The mesh to normalize.
    method: str
        Either "hdm" (heat diffusion for distance calc.) or "fmm" (fast marching method). Defaults to "hdm".
    processes: int
        The number of processes to use for parallel computation.

    Returns
    -------
    trimesh.Trimesh:
        The normalized triangle mesh.
    """
    assert method in ["hdm", "fmm"], "For normalization, choose either 'hdm' or 'fmm' as distance calculation method."

    distances = calculate_local_charts(
        triangle_mesh=triangle_mesh,
        method=method,
        processes=processes,
        max_radius=np.inf,
        compute_angles=False,
        chart_indices=None
    )
    geodesic_diameter = distances.max()
    normalized_vertices = triangle_mesh.vertices / geodesic_diameter
    normalized_vertices = normalized_vertices - np.mean(normalized_vertices, axis=0)

    return trimesh.Trimesh(vertices=normalized_vertices, faces=np.array(triangle_mesh.faces)), geodesic_diameter
