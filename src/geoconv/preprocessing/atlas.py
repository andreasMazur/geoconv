from geoconv.preprocessing.bc.wrapper import (
    compute_barycentric_coordinates,
    compute_barycentric_coordinates_random_points
)
from geoconv.preprocessing.distance_computation import (
    normalize_shape,
    calculate_local_charts,
    compute_chart_radius_statistics
)
from geoconv.utils.misc import determine_faces_for_charts
from geoconv.utils.parallel_transport import compute_parallel_transport, concat_bc_and_angles

from matplotlib import pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.patches import Circle

import matplotlib as mpl
import numpy as np
import trimesh
import h5py
import os
import warnings


def longest_axis_normalization(triangle_mesh):
    """Normalizes mesh by scaling its longest axis to one and moving its point of mass to zero.

    Parameters
    ----------
    triangle_mesh: trimesh.Trimesh
        The mesh to normalize.

    Returns
    -------
    trimesh.Trimesh:
        The normalized triangle mesh.
    """
    x_length = triangle_mesh.vertices[:, 0].max() - triangle_mesh.vertices[:, 0].min()
    y_length = triangle_mesh.vertices[:, 1].max() - triangle_mesh.vertices[:, 1].min()
    z_length = triangle_mesh.vertices[:, 2].max() - triangle_mesh.vertices[:, 2].min()
    normalized_vertices = triangle_mesh.vertices / np.max([x_length, y_length, z_length])
    normalized_vertices = normalized_vertices - np.mean(normalized_vertices, axis=0)
    return trimesh.Trimesh(vertices=normalized_vertices, faces=triangle_mesh.faces)


def load_available_template_configs(filepath):
    """Loads the template configurations stored by an atlas.

    Parameters
    ----------
    filepath: str | BytesIO
        The filepath to- or bytes of the stored atlas.

    Returns
    -------
    list:
        The template configurations stored in the atlas loaded at 'filepath'.
    """
    template_configs = []
    with h5py.File(filepath, "r") as f:
        # Load barycentric coordinates
        for template_res in f["barycentric_coordinates"].keys():
            template_res_key = tuple([int(x) for x in template_res.split("_")])
            n_radial, n_angular = template_res_key[0], template_res_key[1]
            radius = float(".".join([f"{int(x)}" for x in template_res.split("_")][2:]))
            template_configs.append({
                "n_radial": n_radial,
                "n_angular": n_angular,
                "template_radius": radius
            })
    return template_configs


def load_atlas(filepath):
    """Loads an atlas.

    Parameters
    ----------
    filepath: str | BytesIO
        The filepath to- or bytes of the stored atlas.

    Returns
    -------
    Atlas:
        The loaded atlas.
    """
    if not filepath.endswith(".hdf5"):
        filepath = f"{filepath}.hdf5"
    with h5py.File(filepath, "r") as f:
        # Load mesh
        vertices = np.array(f["triangle_mesh/vertices"])
        faces = np.array(f["triangle_mesh/faces"])
        triangle_mesh = trimesh.Trimesh(vertices=vertices, faces=faces)

        # These attributes were added after the initial atlas format. Defaults keep older atlas files loadable.
        chunks = f.attrs.get("chunks", 1)
        chart_chunks_filepath = f.attrs.get("chart_chunks_filepath", "")
        gauges_chunks_filepath = f.attrs.get("gauges_chunks_filepath", "")

        # Load meta information before charts, since charts may live in a separate NPY file.
        if isinstance(chart_chunks_filepath, bytes):
            chart_chunks_filepath = chart_chunks_filepath.decode("utf-8")
        else:
            chart_chunks_filepath = str(chart_chunks_filepath)

        # Load charts information
        if chart_chunks_filepath:
            charts = np.load(chart_chunks_filepath, mmap_mode="r")
        else:
            charts = np.array(f["charts_information/charts"])
        chart_radii = np.array(f[f"charts_information/chart_radii"])

        # Load custom arrays
        custom_arrays = {key: np.array(arr) for key, arr in f["custom_arrays"].items()}

        # Load meta information
        max_radius = f.attrs.get("max_radius")
        method = f.attrs.get("method")
        processes = f.attrs.get("processes")
        original_geodesic_diameter = f.attrs.get("original_geodesic_diameter")

        # Load chart statistics
        max_chart_radius = f.attrs.get("max_chart_radius")
        min_chart_radius = f.attrs.get("min_chart_radius")
        avg_chart_radius = f.attrs.get("avg_chart_radius")
        std_chart_radius = f.attrs.get("std_chart_radius")
        median_chart_radius = f.attrs.get("median_chart_radius")

        # Load barycentric coordinates
        barycentric_coordinates = {}
        for template_res in f["barycentric_coordinates"].keys():
            template_res_key = tuple([x for x in template_res.split("_")])
            n_radial, n_angular = int(template_res_key[0]), int(template_res_key[1])
            radius = float(".".join(template_res_key[2:]))
            barycentric_coordinates[(n_radial, n_angular, radius)] = np.array(
                f["barycentric_coordinates"][template_res]
            )

        # Load parallel transport angles
        parallel_transport = np.array(f["parallel_transport/transport_angles"])

    # Instantiate loaded atlas
    atlas = Atlas.__new__(Atlas)

    # Set meta information
    atlas.max_radius = max_radius
    atlas.method = method
    atlas.processes = processes
    atlas.chunks = int(chunks)
    atlas.chart_chunks_filepath = (
        chart_chunks_filepath.decode("utf-8") if isinstance(chart_chunks_filepath, bytes) else str(chart_chunks_filepath)
    )
    atlas.gauges_chunks_filepath = (
        gauges_chunks_filepath.decode("utf-8") if isinstance(gauges_chunks_filepath, bytes) else str(gauges_chunks_filepath)
    )
    atlas.original_geodesic_diameter = original_geodesic_diameter

    # Set chart statistics
    atlas.max_chart_radius = max_chart_radius
    atlas.min_chart_radius = min_chart_radius
    atlas.avg_chart_radius = avg_chart_radius
    atlas.std_chart_radius = std_chart_radius
    atlas.median_chart_radius = median_chart_radius

    # Set triangle mesh and charts
    atlas.triangle_mesh = triangle_mesh
    atlas.charts = charts
    atlas.chart_radii = chart_radii

    # Set barycentric coordinates
    atlas.barycentric_coordinates = barycentric_coordinates

    # Set parallel transport angles
    atlas.parallel_transport = parallel_transport

    # Set custom arrays
    atlas.custom_arrays = custom_arrays

    # Return instantiated atlas
    return atlas


class Atlas:
    """A class that computes, administrates and visualizes sets of local charts for one shape.

    Attributes
    ----------
    max_radius: float
        The maximal radius of charts during chart-computation.
    method: str
        The method to use to compute geodesic distances and angular direction. Select from ['dgpc', 'fmm', 'hdm].
    processes: int
        The number of concurrent processes to compute local charts and barycentric coordinates.
    triangle_mesh: trimesh.Trimesh
        The shape for which charts are calculated.
    original_geodesic_diameter: float
        The original geodesic diameter of a chart.
    charts: np.ndarray
        The computed charts.
    chart_radii: np.ndarray
        An array of maximal geodesic distances for the computed charts.
    max_chart_radius: float
        The maximal observed geodesic distance among all charts.
    min_chart_radius: float
        The minimal observed geodesic distance among all charts.
    avg_chart_radius: float
        The average observed geodesic distance among all charts.
    std_chart_radius: float
        The standard deviation of observed geodesic distances among all charts.
    median_chart_radius: float
        The median observed geodesic distance among all charts.
    barycentric_coordinates: dict
        A dictionary that contains barycentric coordinates that are computed with the given charts.
    chunks: int
        The number of chunks the triangle mesh is divided into during preprocessing.
    chart_chunks_filepath: str
        Provide a string in case intermediate geodesic distance results during chart computation should be stored
        on the disk instead of RAM.
    gauges_chunks_filepath: str
        Provide a string in case intermediate geodesic distance results during chart computation should be stored
        on the disk instead of RAM.
    """
    def __init__(self,
                 triangle_mesh,
                 max_radius,
                 method="hdm",
                 normalization_method="hdm",
                 processes=1,
                 charts=None,
                 init_with_parallel_transport=True,
                 chunks=1,
                 chart_chunks_filepath="",
                 gauges_chunks_filepath=""):
        """Initializes the object.
            
        Parameters
        ----------
        triangle_mesh: trimesh.Trimesh
            The triangle mesh for which charts shall be computed.
        max_radius: float
            The max radius of local charts.
        method: str
            The charting algorithm.
        normalization_method: str | None
            The charting algorithm used to compute the geodesic diameter for mesh-normalization.
        processes: int
            The number of concurrent processes to compute local charts and barycentric coordinates.
        charts: np.ndarray | None
            When given, existing charts for the given triangle mesh.
        init_with_parallel_transport: bool
            Whether to compute the parallel transport during Atlas initialization.
        chunks: int
            The number of chunks the triangle mesh is divided into during preprocessing.
        chart_chunks_filepath: str
            Provide a string in case intermediate geodesic distance results during chart computation should be stored
            on the disk instead of RAM.
        gauges_chunks_filepath: str
            Provide a string in case intermediate geodesic distance results during chart computation should be stored
            on the disk instead of RAM.
        """
        ######################################################################
        # Miscellaneous
        ######################################################################
        self.max_radius = max_radius
        self.method = method
        self.processes = processes
        self.chunks = chunks
        self.chart_chunks_filepath = chart_chunks_filepath
        self.gauges_chunks_filepath = gauges_chunks_filepath

        # Placeholder for custom numpy arrays (e.g., vertex associated ground truth values)
        self.custom_arrays = {}

        ######################################################################
        # I) Chart preparation
        ######################################################################
        # Normalize mesh
        if normalization_method == "longest_axis":
            self.triangle_mesh = longest_axis_normalization(triangle_mesh)
            geodesic_diameter = -1.
        elif normalization_method is None:
            print("No shape normalization conducted since 'normalization_method = None'.")
            self.triangle_mesh = triangle_mesh
            geodesic_diameter = -1.
        else:
            self.triangle_mesh, geodesic_diameter = normalize_shape(
                triangle_mesh,
                method=normalization_method,
                processes=processes
            )
        self.original_geodesic_diameter = geodesic_diameter

        # Compute local charts
        if charts is None:
            self.charts = calculate_local_charts(
                triangle_mesh=self.triangle_mesh,
                method=method,
                processes=processes,
                max_radius=max_radius,
                compute_angles=True,
                chart_indices=None,
                in_cartesian=True,
                chunks=self.chunks,
                charts_path=self.chart_chunks_filepath
            )
        else:
            warnings.warn(
                f"You've provided charts to instantiate the Atlas-class. This class assumes local coordinates to be "
                f"given in geodesic polar coordinates. If you provided Cartesian coordinates, this class will return "
                f"wrong information on your local charts."
            )
            self.charts = charts

        # Compute chart radii statistics
        chart_stats = compute_chart_radius_statistics(self.charts, chunks=self.chunks, charts_are_in_cart=True)
        self.chart_radii = chart_stats["chart_radii"]
        self.max_chart_radius = chart_stats["max_chart_radius"]
        self.min_chart_radius = chart_stats["min_chart_radius"]
        self.avg_chart_radius = chart_stats["avg_chart_radius"]
        self.std_chart_radius = chart_stats["std_chart_radius"]
        self.median_chart_radius = chart_stats["median_chart_radius"]

        ######################################################################
        # II) Barycentric coordinates preparation
        ######################################################################
        self.barycentric_coordinates = {}

        ######################################################################
        # III) Compute parallel transport angles relative to GeoConv's charts
        ######################################################################
        self.parallel_transport = np.array([-1.])
        if init_with_parallel_transport:
            self.determine_parallel_transport_angles()

    def save_training_data(self, filepath, save_vertices=True, save_parallel_transport=False):
        """Saves only information that is required to train surface CNNs.

        Parameters
        ----------
        filepath: str
            The location at which to store the atlas information.
        save_vertices: bool
            Whether to save the vertices of the atlas information.
        save_parallel_transport: bool
            Whether to save the entire angle matrix for the parallel transport of the atlas information.
            If 'False', only the required angles are saved.
        """
        # Create directory to store information in
        os.makedirs(filepath, exist_ok=True)

        # Save mesh vertices
        if save_vertices:
            np.save(f"{filepath}/vertices.npy", self.triangle_mesh.vertices)

        # Save barycentric coordinates
        for template_res, bc in self.barycentric_coordinates.items():
            # Concatenate mesh vertices and barycentric coordinates
            bc_and_angles = concat_bc_and_angles(bc, self.parallel_transport)

            radius = '_'.join(f'{template_res[2]}'.split('.'))
            np.save(
                f"{filepath}/barycentric_coordinates_{template_res[0]}_{template_res[1]}_{radius}.npy",
                bc_and_angles
            )

        # Save angles for parallel transport
        if save_parallel_transport:
            np.save(f"{filepath}/parallel_transport.npy", self.parallel_transport)

        # Save custom arrays, such as ground truth values or custom input features
        for key, value in self.custom_arrays.items():
            np.save(f"{filepath}/{key}.npy", value)

    def save(self, filepath, validate_save=True, try_no=1):
        """Saves the entire atlas.

        Parameters
        ----------
        filepath: str
            The location at which to store the atlas.
        validate_save: bool
            Whether to load the atlas once to validate the savefile.
        try_no: int
            The number of times that have been attempted to save the atlas.
        """

        filepath = f"{filepath}.hdf5" if not filepath.endswith(".hdf5") else filepath
        filepath_tmp = f"{os.path.dirname(filepath)}/{filepath.split('/')[-1][:-5]}.tmp.hdf5"
        f = h5py.File(filepath_tmp, "w")
        try:
            # Save mesh information
            h5_triangle_mesh = f.create_group("triangle_mesh")
            h5_triangle_mesh.create_dataset(
                "vertices", data=np.asarray(self.triangle_mesh.vertices), compression="gzip"
            )
            h5_triangle_mesh.create_dataset("faces", data=np.asarray(self.triangle_mesh.faces), compression="gzip")

            # Save chart information
            h5_charts_information = f.create_group("charts_information")
            if not self.chart_chunks_filepath:
                h5_charts_information.create_dataset("charts", data=self.charts)
            h5_charts_information.create_dataset("chart_radii", data=self.chart_radii)

            # Save meta information
            f.attrs["max_radius"] = self.max_radius
            f.attrs["method"] = self.method
            f.attrs["processes"] = self.processes
            f.attrs["chunks"] = self.chunks
            f.attrs["chart_chunks_filepath"] = self.chart_chunks_filepath
            f.attrs["gauges_chunks_filepath"] = self.gauges_chunks_filepath
            f.attrs["original_geodesic_diameter"] = self.original_geodesic_diameter

            # Save chart radius statistics
            f.attrs["max_chart_radius"] = self.max_chart_radius
            f.attrs["min_chart_radius"] = self.min_chart_radius
            f.attrs["avg_chart_radius"] = self.avg_chart_radius
            f.attrs["std_chart_radius"] = self.std_chart_radius
            f.attrs["median_chart_radius"] = self.median_chart_radius

            # Save computed barycentric coordinates
            h5_bc_information = f.create_group("barycentric_coordinates")
            for (n_radial, n_angular, radius), bc in self.barycentric_coordinates.items():
                h5_bc_information.create_dataset(
                    f"{n_radial}_{n_angular}_{'_'.join(f'{radius}'.split('.'))}", data=bc, compression="gzip"
                )

            # Save computed rotation angles for parallel transport
            h5_parallel_transport = f.create_group("parallel_transport")
            h5_parallel_transport.create_dataset("transport_angles", data=self.parallel_transport, compression="gzip")

            # Save custom arrays
            h5_custom_arrays = f.create_group("custom_arrays")
            for key, arr in self.custom_arrays.items():
                h5_custom_arrays.create_dataset(key, data=arr, compression="gzip")

            # Make sure that everything is saved
            f.flush()
            os.fsync(f._id.get_vfd_handle())
        finally:
            f.close()
        if validate_save:
            if try_no > 10:
                raise RuntimeError(f"Could not save {filepath} after {try_no} attempts.")
            try:
                print(f"Verifying savefile: {filepath}")
                load_atlas(filepath_tmp)
                os.replace(filepath_tmp, filepath)
                print(f"Verified.")
            except KeyError:
                print(f"Savefile-verification failed. Retrying to save {filepath}..")
                os.remove(filepath_tmp)
                self.save(filepath, try_no=try_no + 1)
        else:
            os.replace(filepath_tmp, filepath)

    def visualize_chart(self,
                        chart_idx,
                        visualize_3d=False,
                        additional_3d_scatter_dots=None,
                        show_statistics=True,
                        show_vertex_indices=False,
                        save_path="",
                        x_lims=None,
                        y_lims=None,
                        plot_title=True,
                        show_figure=True,
                        x_tick_labels=None,
                        y_tick_labels=None,
                        additional_scatter_dots=None,
                        fig=None,
                        ax=None):
        """Visualizes one chart of the atlas.

        Parameters
        ----------
        chart_idx: int
            The index of the chart to visualize.
        visualize_3d: bool
            Whether to show the chart on the shape in 3D.
        additional_3d_scatter_dots: np.ndarray | None
            An N x 3 shaped array, containing dots which are supposed to be displayed in the 3D plot.
        show_statistics: bool
            Whether to include statistics in the plot.
        show_vertex_indices: bool
            Whether to include vertex indices at their corresponding positions in the plot.
        save_path: str
            The path where to save the plot. If the empty string is provided, the plot will not be saved.
        x_lims: tuple | None
            The min- and max values for the x-axis.
        y_lims: tuple | None
            The min- and max values for the y-axis.
        plot_title: bool
            Whether to show the title of the plot.
        show_figure: bool
            whether to show the figure.
        x_tick_labels: list
            A list of labels for the x-ticks.
        y_tick_labels: list
            A list of labels for the y-ticks.
        additional_scatter_dots: np.ndarray | None
            An array of shape (n, 2) that scatters the given 2D points into the plot.
        fig: matplotlib.figure.Figure | None
            The figure to draw on. If provided, 'ax' has also to be provided.
        ax: matplotlib.axes.Axes | None
            The axis, on which the chart should be drawn. If provided, 'fig' has also to be provided.

        Returns
        -------
        matplotlib.axes.Axes:
            The axis, on which the chart was drawn on.
        """
        if visualize_3d:
            # Cartesian to polar conversion for visualization
            selected_chart = self.charts[chart_idx][self.charts[chart_idx, :, 0] != np.inf]
            selected_chart = np.stack(
                [np.linalg.norm(selected_chart, axis=-1), np.arctan2(selected_chart[:, 1], selected_chart[:, 0])],
                axis=-1
            )

            # Create scatter point cloud
            if additional_3d_scatter_dots is not None:
                scatter_pc = trimesh.PointCloud(additional_3d_scatter_dots)
            else:
                scatter_pc = trimesh.PointCloud(np.zeros(shape=(0, 3)))

            # Visualize radial coordinates
            color_array = np.full((self.charts.shape[0], 4), fill_value=[1, 1, 1, 0.75])
            chart = selected_chart[:, 0]
            chart = (chart - chart.min()) / (chart.max() - chart.min())
            colors = mpl.colormaps["Reds"](chart)
            color_array[self.charts[chart_idx, :, 0] != np.inf] = colors
            trimesh.Scene([trimesh.PointCloud(self.triangle_mesh.vertices, colors=color_array), scatter_pc]).show()

            # Visualize angular coordinates
            color_array = np.full((self.charts.shape[0], 4), fill_value=[1, 1, 1, 0.75])
            chart = selected_chart[:, 1]
            chart = (chart - chart.min()) / (chart.max() - chart.min())
            colors = mpl.colormaps["Greens"](chart)
            color_array[self.charts[chart_idx, :, 0] != np.inf] = colors
            trimesh.Scene([trimesh.PointCloud(self.triangle_mesh.vertices, colors=color_array), scatter_pc]).show()

        # Create plot
        assert None not in [fig, ax], (
            f"You have to provide either none or both arguments for 'ax' and 'fig'. You passed: "
            f"fig = '{fig}' and ax = '{ax}' to this function."
        )
        if ax is None and fig is None:
            fig, ax = plt.subplots()

        # Read chart
        chart = self.charts[chart_idx]
        chart = chart[chart[:, 0] != np.inf]

        # Retrieve faces and geodesic triangles
        chart_faces, chart_triangles = self.get_faces_and_triangles(chart_indices=np.array([chart_idx]))

        # Scatter plot
        polygons = PolyCollection(chart_triangles[chart_idx], alpha=0.4, edgecolors="red")
        ax.add_collection(polygons)

        # Annotate each point with its number
        if show_vertex_indices:
            cf = chart_faces[chart_idx]
            ct = chart_triangles[chart_idx]
            for f, t in zip(cf, ct):
                for idx in range(3):
                    plt.text(t[idx][0], t[idx][1], str(f[idx]), fontsize=8, ha="right", va="bottom")

        # Mark center
        ax.scatter(0., 0., color="black", s=10, label="Chart origin")

        # Circle
        if show_statistics:
            # Min radius
            circle_min = Circle(
                xy=(0., 0.),
                radius=float(self.min_chart_radius),
                color="blue",
                alpha=0.75,
                fill=False,
                linestyle='-',
                label="Min. radius"
            )
            ax.add_patch(circle_min)

            # Max radius
            circle_max = Circle(
                xy=(0., 0.),
                radius=float(self.max_chart_radius),
                color="red",
                alpha=0.75,
                fill=False,
                linestyle='-',
                label="Max. radius"
            )
            ax.add_patch(circle_max)

            # Average radius
            circle_avg = Circle(
                xy=(0., 0.),
                radius=float(self.avg_chart_radius),
                color="green",
                alpha=0.75,
                fill=False,
                linestyle='-.',
                label="Avg. radius"
            )
            ax.add_patch(circle_avg)

            # Median radius
            circle_median = Circle(
                xy=(0., 0.),
                radius=float(self.median_chart_radius),
                color="orange",
                alpha=0.75,
                fill=False,
                linestyle='-.',
                label="Median radius"
            )
            ax.add_patch(circle_median)

            eps = 0.01 * self.max_chart_radius

            # Set plot limits
            if x_lims is None:
                ax.set_xlim(-self.max_chart_radius - eps, self.max_chart_radius + eps)
            else:
                ax.set_xlim(*x_lims)
            if y_lims is None:
                ax.set_ylim(-self.max_chart_radius - eps, self.max_chart_radius + eps)
            else:
                ax.set_ylim(*y_lims)

            fig.subplots_adjust(right=0.79)
            fig.legend(loc="lower right", bbox_to_anchor=(1.0, 0.5), fontsize="small")
        else:
            eps = 0.01 * chart[:, 0].max()

            # Set plot limits
            if x_lims is None:
                ax.set_xlim(chart[:, 0].min() - eps, chart[:, 0].max() + eps)
            else:
                ax.set_xlim(*x_lims)
            if y_lims is None:
                ax.set_ylim(chart[:, 1].min() - eps, chart[:, 1].max() + eps)
            else:
                ax.set_ylim(*y_lims)

        # Scatter additional 2D points if given
        if additional_scatter_dots is not None:
            ax.scatter(additional_scatter_dots[:, 0], additional_scatter_dots[:, 1])

        # Whether to plot the title
        if plot_title:
            ax.set_title(f"Config: origin idx {chart_idx} - max-radius {self.max_radius} - method {self.method}")

        # Whether to save the plot
        if len(save_path) > 0:
            plt.savefig(save_path)

        # Set x-tick labels
        if x_tick_labels is not None:
            ax.set_xticklabels(x_tick_labels)

        # Set y-tick labels
        if y_tick_labels is not None:
            ax.set_yticklabels(y_tick_labels)

        plt.grid()
        plt.tight_layout()
        if show_figure:
            plt.show()
            return ax
        else:
            return ax

    def get_ambient_space_coordinates(self,
                                      chart_indices,
                                      surface_points,
                                      normal_offset=0.,
                                      verbose=True,
                                      processes=None):
        """Determines the ambient space coordinates of given surface points within a local chart.

        Parameters
        ----------
        chart_indices: np.ndarray
            A 1D-array of shape (N, ). Each entry represents an index of the chart (i.e., the vertex index of the
            chart's origin). Entry 'chart_indices[i]' is the used chart for 'surface_points[i]'.
        surface_points: numpy.ndarray
            A 1D-array of shape (N, 2), that contains the points for which ambient space coordinates are determined.
            Any of them needs to be within the local chart. Entry 'chart_indices[i]' is the used chart for
            'surface_points[i]'.
        normal_offset: float
            This floating number controls how far the ambient points are translated along the point-normal of the
            chart's origin vertex.
        verbose: bool
            Whether a progress bar for BC-computation should be displayed.
        processes: int
            The number of concurrent processes to use for BC-computation.

        Returns
        -------
        np.ndarray:
            An array containing the three-dimensional ambient space coordinates for the given surface points.
        """
        # Compute barycentric coordinates
        processes = self.processes if processes is None else processes
        bc = compute_barycentric_coordinates_random_points(
            self, chart_indices, surface_points, processes=processes, verbose=verbose
        )

        # Get 3D triangles
        indices = bc[..., 1].astype(np.int32)
        surrounding_ambient_coords = self.triangle_mesh.vertices[indices]

        # Get ambient coordinates of query surface points via barycentric coordinates interpolation
        ambient_coordinates = np.einsum("bc,bcd->bd", bc[..., 0], surrounding_ambient_coords)

        # Translate along normal vector
        if normal_offset != 0.:
            normal_translation = self.triangle_mesh.vertex_normals[chart_indices] * normal_offset
            ambient_coordinates += normal_translation

        return ambient_coordinates

    def determine_barycentric_coordinates(self, n_radial, n_angular, template_radius):
        """Computes and stores barycentric coordinates for one template resolution.

        Parameters
        ----------
        n_radial: int
            The number of radial coordinates.
        n_angular: int
            The number of angular coordinates.
        template_radius: float
            The template radius.
        """
        self.barycentric_coordinates[(n_radial, n_angular, template_radius)] = compute_barycentric_coordinates(
            self, n_radial=n_radial, n_angular=n_angular, radius=template_radius
        )

    def determine_parallel_transport_angles(self):
        """Computes and stores parallel transport angles"""
        self.parallel_transport = compute_parallel_transport(atlas=self)

    def get_faces_and_triangles(self, chart_indices=None):
        """Retrieves faces and geodesic triangles.

        Parameters
        ----------
        chart_indices: np.ndarray
            A 1D-array of shape (N, ). Each entry represents an index of the chart (i.e., the vertex index of the
            chart's origin). Entry 'chart_indices[i]' is the used chart for 'query_points[i]'.

        Returns
        -------
        (dict, dict):
            The first dictionary contains the faces and the second dictionary contains the synchronized triangles.
        """
        chart_faces = determine_faces_for_charts(self.triangle_mesh, self.charts, chart_indices=chart_indices)
        chart_triangles = {k: np.array(self.charts[k][v]) for k, v in chart_faces.items()}
        return chart_faces, chart_triangles

    def store_array(self, dictionary):
        """Stores custom arrays in the atlas.

        Parameters
        ----------
        dictionary: np.ndarray
            A dictionary of custom arrays the Atlas is supposed to remember.
        """
        self.custom_arrays.update(dictionary)

    def charts_linear_transform(self, linear_transformation):
        """Applies a linear transform to the atlas charts.

        Parameters
        ----------
        linear_transformation: np.ndarray
            The linear transformation.
        """
        assert linear_transformation.shape == (2, 2), "The linear transformation must be a single 2 by 2 matrix."

        # 1.) Transform charts - TODO: chunkify
        charts = np.einsum("ij,xyj->xyi", linear_transformation, self.charts)

        # 2.) Translate Cartesian to polar coordinates
        radii = np.linalg.norm(charts, axis=-1)
        radii[np.isnan(radii)] = np.inf

        angles = np.arctan2(charts[..., 1], charts[..., 0])
        angles[np.isnan(angles)] = -1.
        charts = np.stack([radii, angles], axis=-1)

        return Atlas(
            triangle_mesh=self.triangle_mesh,
            max_radius=self.max_radius,
            method=self.method,
            normalization_method=None,
            processes=self.processes,
            charts=charts
        )
