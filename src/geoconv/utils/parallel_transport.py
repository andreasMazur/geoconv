from geoconv.utils.misc import chunkify, update_disk_arr

from tqdm import tqdm

import potpourri3d as pp3d
import numpy as np


def get_atlas_frames(atlas, fallback_solutions):
    """Uses the atlas' chart to obtain an 3D ambient space representation of the chart's x-axis.

    Parameters
    ----------
    atlas: Atlas
        The atlas which stores the N charts whose 3D x-axis should be determined.
    fallback_solutions: np.ndarray
        An array with three entries that's returned in case the chart is distorted, i.e., when it's containing only
        the origin vertex. In these cases, no x-axis can be determined.

    Returns
    -------
    (np.ndarray, np.ndarray, float):
        Two arrays of shape (N, 3). The first contains the 3D x-axes of all atlas charts. The second contains 3D y-axes
        of all atlas charts.
    """
    # Verify that enough fallback solutions are available
    n_charts = atlas.charts.shape[0]
    assert fallback_solutions.shape[0] == n_charts, (
        f"You need to provide a fallback solution for each vector that you expect. Currently you expect "
        f"{n_charts} ambient space vectors but provide only {fallback_solutions.shape[0]} fallbacks."
    )

    # Chunkify to reduce "chart_faces" and "chart_triangles" in BC computation
    chart_indices = np.arange(n_charts)
    chart_indices = chunkify(chart_indices, chunks=atlas.chunks)

    all_gc_x_axes = []
    for subset_chart_indices in tqdm(chart_indices, postfix="Retrieving chart gauges.."):
        # Determine 2D axis length
        # 'radial_coordinates': (subset, n_vertices)
        radial_coordinates = np.linalg.norm(atlas.charts[subset_chart_indices], axis=-1)
        axis_len = radial_coordinates[np.logical_and(radial_coordinates != np.inf, radial_coordinates > 0.)].mean()

        # 'axes': (subset, 2)
        axes = np.tile(np.array([[axis_len, 0.]]), (subset_chart_indices.shape[0], 1))

        # Get ambient space representation of all chart axes
        # 'gc_axes': (subset, 3)
        gc_x_axes = atlas.get_ambient_space_coordinates(
            chart_indices=subset_chart_indices,
            surface_points=axes,
            normal_offset=0.,
            verbose=False,
            processes=atlas.processes
        )
        gc_x_axes = gc_x_axes - np.asarray(atlas.triangle_mesh.vertices[subset_chart_indices])

        # Normalize axes lengths to one or add fallback solution to result in case of degenerate charts
        # 'gc_axes': (subset, 1)
        axis_norms = np.linalg.norm(gc_x_axes, axis=-1)[:, None]
        gc_x_axes = np.where(axis_norms > 0, gc_x_axes / axis_norms, fallback_solutions[subset_chart_indices])

        if len(atlas.gauges_chunks_filepath) > 0:
            update_disk_arr(atlas.gauges_chunks_filepath, arr_to_add=gc_x_axes)
        else:
            all_gc_x_axes.append(gc_x_axes)

    # 'return': (n_vertices, 3)
    if len(atlas.gauges_chunks_filepath) > 0:
        return np.load(atlas.gauges_chunks_filepath, mmap_mode="r")
    else:
        return np.concatenate(all_gc_x_axes, axis=0)


def compute_parallel_transport(atlas):
    """Computes the parallel transport of x-axes between all pairs of charts of a surface.

    This function uses the Vector Heat method to compute parallel transports:
    > [The Vector Heat Method](https://dl.acm.org/doi/10.1145/3243651)
    > Nicolas Sharp, Yousuf Soliman and Keenan Crane

    Implementation for the Vector Heat method available at:
    > https://github.com/nmwsharp/potpourri3d

    Furthermore, GeoConv's charts and potpourri3d's MeshVectorHeatSolver initialize local gauges that do not align in
    general. To address this issue, we follow the idea of the coordinate expression for parallel transports described
    in Section 3.3.1 in:

    > [Coordinate Independent Convolutional Networks](https://arxiv.org/pdf/2106.06020)
    > Maurice Weiler, Patrick Forré, Erik Verlinde, and Max Welling

    According to Eq.33, the coordinate expression of a transport is given relative to the selected frames:

    g_\gamma^{A B} = \psi_p^A \circ P_\gamma \circ (\psi_q^B)^{-1} \in GL(d)

    In practice, we compute the transport angle using:

    \theta = atan2(a \times b, a^t b)

    Thereby, 'a' is represented relative to frame A and 'b' is 'a's transport represented relative to frame B. We can
    simplify this notation by transporting A's x-axis [1 0], which yields the transported vector b = [b_x b_y].
    Since a = [1 0], we are left with:

    \theta = atan2(b_y, b_x)

    For this, however, we want both 'a' and 'b' to be represented in GeoConv's frames. These do not align with the
    frames that Potpourri3D's MeshVectorHeatSolver uses. Therefore, we compute basis changes (between 3D LRFs with
    z-coordinates set to zero):

    - Step 1) Select GC's x-axis: v^{GC} = [1 0]
    - Step 2) Perform a basis change to PP's frame: v_{GC}^{PP} = [x y]
    - Step 3) Compute the transport: P(v_{GC}^{PP})^{PP} = [\tilde{x} \tilde{y}]
    - Step 4) Perform a basis change back to GC's frame: P(v_{GC}^{PP})_{PP}^{GC} = [b_x b_y]
    - Step 5) Compute \theta = atan2(b_y, b_x)

    The transport angle \theta is now computed relative to GeoConv's frames A and B. Lastly, considering that we
    interpret the given manifold to be an SO(2)-structure, i.e., all its tangent space bases can be transitioned into
    each other using rotations from SO(2), we can implement basis changes as rotations of reference directions. The
    reference direction is given by the zero-degree direction of the polar coordinate system in a tangent space.

    Parameters
    ----------
    atlas: Atlas
        An atlas containing the triangle mesh for whose vertex pairs parallel transport angles shall be computed.

    Return
    ------
    np.ndarray:
        A (N x N) matrix, where N equals the amount of vertices of 'triangle_mesh'. Entry [a, b] contains the
        rotation angle that the x-axis in the local chart at vertex 'a' has to be rotated with to be represented in the
        local chart at vertex 'b'.
    """
    # Initialize solver
    solver = pp3d.MeshVectorHeatSolver(V=atlas.triangle_mesh.vertices, F=atlas.triangle_mesh.faces)

    # 3D LRFs from potpourri3d
    # 'pp_?_axes': (n_vertices, 3)
    pp_x_axes, pp_y_axes, _ = solver.get_tangent_frames()
    pp_x_axes = pp_x_axes / np.linalg.norm(pp_x_axes, axis=-1)[:, None]
    pp_y_axes = pp_y_axes / np.linalg.norm(pp_y_axes, axis=-1)[:, None]

    # Reference direction from GeoConv charts
    # 'gc_x_axes': (n_vertices, 3)
    gc_x_axes = get_atlas_frames(atlas, fallback_solutions=pp_x_axes)

    # Step 1 and 2) Represent GeoConv's x-axes in Potpourri3d coordinates
    # 'gc_x_axes_wrt_pp': (n_vertices, 2)
    gc_x_axes_wrt_pp = np.stack(
        [
            np.einsum("vi,vi->v", gc_x_axes, pp_x_axes),
            np.einsum("vi,vi->v", gc_x_axes, pp_y_axes)
        ], axis=-1
    )
    # 'gc_x_axis_angles_wrt_pp': (n_vertices, )
    gc_x_axis_angles_wrt_pp = np.arctan2(gc_x_axes_wrt_pp[:, 1], gc_x_axes_wrt_pp[:, 0])

    # All parallel transport angles
    angles_n_x_n = []

    # Compute parallel transports
    for idx in tqdm(np.arange(gc_x_axes_wrt_pp.shape[0]), desc="Computing parallel transport..."):
        # Step 3) Transport Potpourri3d's representation of GeoConv's x-axes
        result = solver.transport_tangent_vector(v_ind=idx, vector=gc_x_axes_wrt_pp[idx])

        # Step 4 and 5) Perform a basis change of the result back into GeoConv coordinates and compute transport angles
        # from GeoConv representations
        #
        # We have: i - start vertex; j - destination vertex; atan2(r_y, r_x) - angle of [r_x r_y] in PP frame
        #          \theta_{ij}^{PP} = atan2(r_y, r_x) - \alpha_i             [PP transport angle]
        #          \theta_{ij}^{GC} = \theta_{ij}^{PP} + \alpha_i - \alpha_j [GC transport angle conversion]
        # Substitute: \theta_{ij}^{GC} = atan2(r_y, r_x) - \alpha_i + \alpha_i - \alpha_j = atan2(r_y, r_x) - \alpha_j
        transport_angles = np.mod(np.arctan2(result[:, 1], result[:, 0]) - gc_x_axis_angles_wrt_pp, 2 * np.pi)
        transport_angles[np.isclose(transport_angles, 2 * np.pi)] = 0.
        angles_n_x_n.append(transport_angles)

    # Return the parallel transport angles
    return np.array(angles_n_x_n)


def concat_bc_and_angles(bc, angles):
    """Retrieves the required angles for given barycentric coordinates and concatenates bc and angles in the last axis.

    Parameters
    ----------
    bc: np.ndarray
        The barycentric coordinates of shape (n_vertices, n_radial, n_angular, 3, 2).
    angles: np.ndarray
        The (n_vertices x n_vertices) matrix containing frame rotation angles. Entry [i, j] describes the rotation of
        the x-axis of frame i when represented in frame j.

    Returns
    -------
    np.ndarray:
        An array containing barycentric coordinates and the corresponding frame rotation angles. For each interpolation
        neighbor, the method selects the angle from the neighbor frame to the source frame. The surface convolution
        layer subsequently uses the negative of this angle to transform feature coordinates into the source frame.

        The final array has shape:
        (n_vertices, n_radial, n_angular, 3, 3).
    """
    # Get indices of barycentric coordinates
    # 'bc_indices': (n_vertices, n_radial, n_angular, 3)
    bc_indices = bc[..., 1].astype(np.int32)

    # Invert angle matrix: from neighbor frame to source frame
    angles = np.mod(-angles, 2 * np.pi)
    angles[np.isclose(angles, 2 * np.pi)] = 0.

    # Gather angles: from neighbor frame to source frame
    # 'np.arange(bc.shape[0])[:, None, None, None]' : (n_vertices,        1,         1, 1)
    # 'bc_indices'                                  : (n_vertices, n_radial, n_angular, 3)
    # 'angles'                                      : (n_vertices, n_radial, n_angular, 3)
    angles = angles[np.arange(bc.shape[0])[:, None, None, None], bc_indices]

    # Concat bc and angles
    # 'return' : (n_vertices, n_radial, n_angular, 3, 3)
    return np.concatenate([bc, angles[..., None]], axis=-1)
