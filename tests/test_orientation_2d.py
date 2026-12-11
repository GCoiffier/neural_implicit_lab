import pytest
import numpy as np
import mouette as M
import implicitlab as IL
from implicitlab.data.geometry import prepare_geometry
from data.test_data import *


def even_odd_inside(polyline, query):
    """Point in polygon test by ray casting. Does not depend on the orientation of the edges."""
    V = np.asarray(polyline.vertices)[:, :2]
    E = np.asarray(polyline.edges, dtype=int)
    A, B = V[E[:, 0]], V[E[:, 1]]
    x, y = query[:, 0:1], query[:, 1:2]
    crosses = (A[:, 1] > y) != (B[:, 1] > y) # edge crosses the horizontal line through the query
    with np.errstate(divide="ignore", invalid="ignore"):
        x_intersection = A[:, 0] + (y - A[:, 1]) * (B[:, 0] - A[:, 0]) / (B[:, 1] - A[:, 1])
    n_crossings = np.sum(crosses & (x_intersection > x), axis=1)
    return n_crossings % 2 == 1


def square(clockwise: bool):
    V = [[-1., -1., 0.], [1., -1., 0.], [1., 1., 0.], [-1., 1., 0.]]
    E = [[0, 1], [1, 2], [2, 3], [3, 0]]
    if clockwise:
        E = [[b, a] for (a, b) in E]
    return prepare_geometry(M.mesh.from_arrays(np.array(V), E=np.array(E)))


@pytest.mark.parametrize("clockwise", [False, True])
def test_square_orientation(clockwise):
    geometry = square(clockwise)
    query = np.array([[0., 0.], [5., 5.], [-5., 0.]])
    sdf = IL.fields.Distance(geometry, signed=True).compute(query)
    occ = IL.fields.Occupancy(geometry, v_in=-1., v_out=1., v_on=0.).compute(query)
    assert sdf[0] < 0 and np.all(sdf[1:] > 0)
    assert np.array_equal(occ, [-1., 1., 1.])


@pytest.mark.parametrize("name, geometry_object", [
    ("dauphin2d_pl", dauphin2d_pl()),
    ("dauphin2d_surf", IL.data.extract_boundary_polyline_from_2D_mesh(dauphin2d_surface())),
    ("dragon", IL.data.extract_boundary_polyline_from_2D_mesh(dragon())),
])
def test_sign_matches_inside(name, geometry_object):
    np.random.seed(0)
    query = np.random.uniform(-1.5, 1.5, size=(10_000, 2))
    inside = even_odd_inside(geometry_object, query)
    sdf = IL.fields.Distance(geometry_object, signed=True).compute(query)
    occ = IL.fields.Occupancy(geometry_object, v_in=-1., v_out=1., v_on=0.).compute(query)
    far = np.array([[5., 5.], [-5., 0.], [0., -5.]])
    assert np.all(IL.fields.Distance(geometry_object, signed=True).compute(far) > 0)
    assert np.mean((sdf < 0) == inside) > 0.999
    assert np.mean((occ < 0) == inside) > 0.999


def test_inconsistent_polyline_unchanged():
    # polyline whose edges are not chained head to tail: no orientation to fix
    raw = M.mesh.load("tests/data/polyline_intersect.mesh")
    loaded = polyline_2d()
    assert np.array_equal(np.asarray(loaded.edges), np.asarray(raw.edges))
