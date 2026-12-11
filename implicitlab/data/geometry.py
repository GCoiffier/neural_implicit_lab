import mouette as M
from mouette.mesh.datatypes.base import Mesh
import numpy as np
from enum import Enum

class GeometryType(Enum):
    """Enumeration of the kinds of geometrical objects handled by the library.

    A GeometryType attribute `.type` is automatically assigned to every geometrical object loaded by the library. It specifies the nature of the object (point cloud, polyline or surface mesh) and the dimension of its ambient space (2D or 3D). Algorithms access this type to determine if it makes sense to apply a given processing to a given type.

    Attributes:
        POINT_CLOUD_2D: a set of points in the plane.
        POINT_CLOUD_3D: a set of points in space.
        POLYLINE_2D: a set of points connected by edges in the plane (typically a closed curve).
        POLYLINE_3D: a set of points connected by edges in space.
        SURFACE_MESH_2D: a planar surface mesh.
        SURFACE_MESH_3D: a surface mesh in space.
    """

    POINT_CLOUD_2D = 0
    POINT_CLOUD_3D = 1

    POLYLINE_2D = 2
    POLYLINE_3D = 3

    SURFACE_MESH_2D = 4
    SURFACE_MESH_3D = 5

    @classmethod
    def of_geometry_data(cls, geom : Mesh):
        """Infers the geometry type of a mesh object from its class and the dimensionality of its vertex coordinates.

        Note:
            A 3D object whose vertices all lie in a plane (for instance with a constant z coordinate) will be converted to a 2D object.

        Args:
            geom (mouette.mesh.Mesh): the geometrical object. Should be a PointCloud, a PolyLine or a SurfaceMesh.

        Raises:
            Exception: if the type of the object or its dimensionality is not supported.

        Returns:
            GeometryType: the type of the geometrical object.
        """
        dim = get_data_dimensionnality(geom)
        match (dim, type(geom)):
            case (2, M.mesh.PointCloud):
                return cls.POINT_CLOUD_2D
            case (3, M.mesh.PointCloud):
                return cls.POINT_CLOUD_3D
            case (2, M.mesh.PolyLine):
                return cls.POLYLINE_2D
            case (3, M.mesh.PolyLine):
                return cls.POLYLINE_3D
            case (2, M.mesh.SurfaceMesh):
                return cls.SURFACE_MESH_2D
            case (3, M.mesh.SurfaceMesh):
                return cls.SURFACE_MESH_3D
            case _:
                raise Exception("Geometry type not recognized.")

    @property
    def dim(self) -> int:
        """Dimension of the ambient space of the geometry type.

        Returns:
            int: 2 for planar geometries, 3 for geometries embedded in space.
        """
        if self in (GeometryType.POINT_CLOUD_2D, GeometryType.POLYLINE_2D, GeometryType.SURFACE_MESH_2D):
            return 2
        elif self in (GeometryType.POINT_CLOUD_3D, GeometryType.POLYLINE_3D, GeometryType.SURFACE_MESH_3D):
            return 3

def is_normalized(mesh : Mesh) -> bool:
    """Returns True if the geometry is contained in the [-1,1]^d domain.

    Args:
        mesh (Mesh): input mesh

    Returns:
        bool: whether the mesh is normalized between -1 and 1.
    """
    coords = np.asarray(mesh.vertices)
    return np.min(coords) >= -1 and np.max(coords) <= 1. 

def get_data_dimensionnality(mesh : M.mesh.Mesh) -> int:
    bb = M.geometry.AABB.of_mesh(mesh)
    span = bb.span
    if span.size==2: return 2
    return np.sum((span/np.max(span))>1e-8)

def _orient_polyline_counterclockwise(polyline):
    """Reverses all the edges of a 2D polyline if it is oriented clockwise (negative signed area).
    Signed distance and occupancy rely on a counter-clockwise orientation to determine the inside of the shape.

    Only closed and consistently oriented polylines are considered, i.e. every vertex starts as many edges as it ends. Other polylines are returned unchanged.
    Reversing all edges keeps holes oriented opposite to the outer boundary.

    Args:
        polyline (M.mesh.PolyLine): the 2D polyline.

    Returns:
        M.mesh.PolyLine: the polyline, oriented counter-clockwise.
    """
    V = np.asarray(polyline.vertices)[:, :2]
    E = np.asarray(polyline.edges, dtype=int)
    n_starts = np.bincount(E[:, 0], minlength=len(V))
    n_ends = np.bincount(E[:, 1], minlength=len(V))
    if not np.array_equal(n_starts, n_ends):
        return polyline
    # shoelace formula
    signed_area = 0.5 * np.sum(V[E[:, 0], 0] * V[E[:, 1], 1] - V[E[:, 1], 0] * V[E[:, 0], 1])
    if signed_area >= 0:
        return polyline
    return M.mesh.from_arrays(np.asarray(polyline.vertices), E=E[:, ::-1].copy())


def prepare_geometry(geom : Mesh):
    geom_type = GeometryType.of_geometry_data(geom)
    geom = M.transform.normalize(geom)
    geom.geom_type = geom_type
    geom.dim = geom_type.dim

    match geom_type:
        case GeometryType.POLYLINE_2D:
            geom = _orient_polyline_counterclockwise(geom)
            geom.geom_type = GeometryType.POLYLINE_2D
            geom.dim = 2
        case GeometryType.SURFACE_MESH_3D:
            geom = M.mesh.subdivision.triangulate(geom)
            geom.geom_type = GeometryType.SURFACE_MESH_3D
            geom.dim = 3
        case _:
            # Nothing to do in other cases
            pass
    return geom


def _orient_boundary_edges(surface, boundary, vertex_map) -> np.ndarray:
    """Orients the edges of the boundary of a 2D surface mesh so that the interior of the mesh lies on their left (counter-clockwise orientation).
    Needed for signed distance computations, which rely on this orientation to determine the inside of the shape.

    Args:
        surface (M.mesh.SurfaceMesh): the 2D surface mesh.
        boundary (M.mesh.PolyLine): its boundary, as extracted by `M.processing.extract_boundary_of_surface`.
        vertex_map (dict): map from surface vertices to boundary vertices.

    Returns:
        np.ndarray: the oriented edges of the boundary.
    """
    V = np.asarray(surface.vertices)[:, :2]
    opposite_vertex = dict() # oriented edge (i,j) of a face -> third vertex of this face
    for (i, j, k) in surface.faces:
        opposite_vertex[(i, j)] = k
        opposite_vertex[(j, k)] = i
        opposite_vertex[(k, i)] = j
    boundary_to_surface = {b: s for s, b in vertex_map.items()}

    edges = []
    for (a, b) in boundary.edges:
        i, j = boundary_to_surface[a], boundary_to_surface[b]
        k = opposite_vertex.get((i, j), opposite_vertex.get((j, i)))
        edge, to_opposite = V[j] - V[i], V[k] - V[i]
        det = edge[0] * to_opposite[1] - edge[1] * to_opposite[0]
        if det > 0: # third vertex is on the left
            edges.append((a, b))
        else:
            edges.append((b, a))
    return np.asarray(edges, dtype=int)


def extract_boundary_polyline_from_2D_mesh(geometry):
    """Converts a `SURFACE_MESH_2D` into a `POLYLINE_2D` geometrical object by extracting its boundary polyline.

    If the geometry type is not `SURFACE_MESH_2D`, this function does nothing.

    Args:
        geometry (mouette.mesh.Mesh): the input geometry.

    Returns:
        geometry (mouette.mesh.Mesh): The extracted boundary polyline if the input geometry type was SURFACE_MESH_2D. Otherwise, returns the unmodified input geometry.
    """
    if geometry.geom_type != GeometryType.SURFACE_MESH_2D:
        return geometry
    boundary_curve, vertex_map = M.processing.extract_boundary_of_surface(geometry)
    edges = _orient_boundary_edges(geometry, boundary_curve, vertex_map)
    boundary_curve = M.mesh.from_arrays(np.asarray(boundary_curve.vertices), E=edges)
    boundary_curve.geom_type = GeometryType.POLYLINE_2D
    boundary_curve.dim = 2
    return boundary_curve


def load_geometry(file_path : str):
    """Loads a geometrical object from a file on the disk. The created object is a `mouette` mesh type. See [the documentation of mouette](https://gcoiffier.github.io/mouette/datastructures/SurfaceMeshes/) for further information.

    Note:
        By convention:  
        - The geometry object is normalized so that it fits the unit box [-1, 1]^d (where d is its dimension).  
        - All surface meshes are triangulated at import  
        - All 2D polylines are oriented in a counterclockwise order

    Args:
        file_path (str): path to the file. Supported formats are .obj, .mesh, .stl, .xyz and .geogram_ascii

    Returns:
        mouette.mesh.Mesh: a geometry object (whose type depend on what's been read from the file). Can be a PointCloud, a Polyline or a SurfaceMesh.
    """
    geom = M.mesh.load(file_path)
    return prepare_geometry(geom)