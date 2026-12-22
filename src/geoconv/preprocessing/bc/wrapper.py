from geoconv.preprocessing.bc.bc_utils import create_template_matrix, interpolation
from geoconv.utils.misc import chunkify

from tqdm import tqdm
from multiprocessing import Pool

import numpy as np


def compute_barycentric_coordinates(atlas, n_radial=2, n_angular=4, radius=0.05):
    """Compute the barycentric coordinates for a given atlas.

    Parameters
    ----------
    atlas: Atlas
        The atlas for the underlying mesh.
    n_radial: int
        The amount of radial coordinates of the template you wish to use.
    n_angular: int
        The amount of angular coordinates of the template you wish to use.
    radius: float
        The radius of the template of the template you wish to use.

    Returns
    -------
    A 5D-array containing the barycentric coordinates for each template vertex and each chart. It has the following
    structure:
        B[a, b, c, d, e]:
            - a: References chart centered in vertex `a` of object mesh `object_mesh`
            - b: References the b-th radial coordinate of the template
            - c: References the c-th angular coordinate of the template
            - B[a, b, c, :, 0]: Returns the **barycentric coordinates** of the nodes that construct the triangle
                                containing the template vertex (b, c) in chart centered in node `a`
            - B[a, b, c, :, 1]: Returns the **indices** of the nodes that construct the triangle containing the template
                                vertex (b, c) in chart centered in node `a`
    """
    # Fix for what chart BC shall be computed
    chart_indices = np.arange(atlas.triangle_mesh.vertices.shape[0])
    chart_indices = chunkify(chart_indices, chunks=atlas.chunks)

    # Define template vertices at which interpolation values will be needed
    template_matrix = create_template_matrix(
        n_radial=n_radial, n_angular=n_angular, radius=radius, in_cart=True
    ).reshape(-1, 2)

    bc = []
    for sub_list in tqdm(chart_indices, postfix="Computing barycentric coordinates.."):
        # Cross chart indices and template vertices
        query_points = np.tile(template_matrix[None, ...], reps=[sub_list.shape[0], 1, 1]).reshape(-1, 2)
        sub_list = np.tile(sub_list[:, None], reps=[1, n_radial * n_angular]).reshape(-1)

        # Compute barycentric coordinates
        bc.append(
            compute_barycentric_coordinates_random_points(
                atlas=atlas,
                chart_indices=sub_list,
                query_points=query_points,
                processes=atlas.processes,
                verbose=False
            )
        )

    # Concat to one array
    bc = np.concatenate(bc, axis=0)

    # Reshape to standard format
    return bc.reshape(atlas.triangle_mesh.vertices.shape[0], n_radial, n_angular, 3, 2)


def compute_barycentric_coordinates_random_points(atlas, chart_indices, query_points, processes=1, verbose=True):
    """Compute barycentric coordinates for a random set of points within a given chart of an atlas,

    Parameters
    ----------
    atlas: Atlas
        The atlas for the underlying mesh.
    chart_indices: np.ndarray
        A 1D-array of shape (N, ). Each entry represents an index of the chart (i.e., the vertex index of the chart's
        origin). Entry 'chart_indices[i]' is the used chart for 'query_points[i]'.
    query_points: np.ndarray
        A 1D-array of shape (N, 2). The 2D surface points for which barycentric coordinates shall be computed.
        Entry 'chart_indices[i]' is the used chart for 'query_points[i]'.
    processes: int
        The amount of processes to use for parallel computation.
    verbose: bool
        Whether a progress bar should be displayed.

    Returns
    -------
    np.ndarray:
        An array 'bc' of shape (N, 3, 2) that contains all barycentric coordinates. Specifically, 'bc[i]' contains all
        three barycentric coordinates and their associated vertex indices for 'query_points[i]' in the chart whose
        origin is located in the vertex with index 'chart_indices[i]'.
    """
    # Check whether each query point can be associated to a chart
    assert chart_indices.shape[0] == query_points.shape[0], "Each query point must be associated with one chart index!"

    # Determine faces and triangles of required charts
    chart_faces, chart_triangles = atlas.get_faces_and_triangles(chart_indices=np.unique(chart_indices))

    # Create triples
    triples = [
        (query_point, chart_triangles[chart_idx], chart_faces[chart_idx])
        for query_point, chart_idx in zip(query_points, chart_indices)
    ]

    if processes == 1:
        # A single process doesn't need to initialize a process pool
        if verbose:
            bc = [interpolation(*triple) for triple in tqdm(triples, postfix="Computing barycentric coordinates..")]
        else:
            bc = [interpolation(*triple) for triple in triples]
    else:
        # Multiple processes initialize a process pool
        with Pool(processes) as p:
            if verbose:
                bc = p.starmap(
                    interpolation, tqdm(triples, total=len(triples), postfix="Computing barycentric coordinates..")
                )
            else:
                bc = p.starmap(interpolation, triples)

    # Put barycentric coordinates into their standard shape (without batch dimension, cf. return doc-string)
    return np.array(bc).reshape(query_points.shape[0], 3, 2)
