"""User loads, as OsdagBridge's Custom Load tab places them.

A point (kN), line (kN/m) or area (kPa) load, placed by its distance from the centre line of
the first bearing (along the road) and from the left edge of the deck (across it), and
filed under DL, SIDL, DW, LL, EL, WL, TL or a group of the user's own naming.
"""

import pytest

from opensees_analyzer.analysis.influence_surface import InfluenceSolver
from opensees_analyzer.builder.assembly import build_bridge_model
from opensees_analyzer.loads.custom_loads import custom_load_cases
from opensees_analyzer.models.bridge import BridgeInput
from opensees_analyzer.models.custom_load import CustomLoad
from opensees_analyzer.utils.constants import AREA, LINE, POINT
from opensees_analyzer.postprocess.girder_response import analyze_load_case
from opensees_analyzer.utils.constants import DEAD, SURFACING, WIND

pytest.importorskip("opensees_analyzer.solver.backend", reason="needs a finite element solver")

from test_design_forces import BRIDGE, SPAN_M  # noqa: E402


def _downward_total_kn(case):
    return -sum(fy for _, _, fy, *_ in case.nodal_loads)


@pytest.fixture(scope="module")
def model():
    return build_bridge_model(BRIDGE)


def test_a_point_load_puts_down_its_magnitude(model):
    cases = custom_load_cases(model, [CustomLoad("DL", POINT, 50.0, x_from_bearing_m=12.3, z_from_left_edge_m=4.1)])

    assert _downward_total_kn(cases[DEAD]) == pytest.approx(50.0)


def test_a_line_load_puts_down_intensity_times_length(model):
    """A diagonal line from (5, 2) to (20, 10): length 17 m, at 3 kN/m = 51 kN."""
    load = CustomLoad("SIDL", LINE, 3.0, x_from_bearing_m=5.0, z_from_left_edge_m=2.0, x_end_m=20.0, z_end_m=10.0)

    assert _downward_total_kn(custom_load_cases(model, [load])[DEAD]) == pytest.approx(3.0 * 17.0)


def test_an_area_load_puts_down_pressure_times_area(model):
    """A 10 m x 4 m patch at 2.5 kPa = 100 kN."""
    load = CustomLoad("DW", AREA, 2.5, x_from_bearing_m=3.0, z_from_left_edge_m=5.0, x_end_m=13.0, z_end_m=9.0)

    assert _downward_total_kn(custom_load_cases(model, [load])[SURFACING]) == pytest.approx(100.0)


def test_loads_are_filed_under_their_groups(model):
    loads = [
        CustomLoad("DL", POINT, 10.0, 5.0, 5.0),
        CustomLoad("SIDL", POINT, 10.0, 6.0, 5.0),
        CustomLoad("WL", POINT, 10.0, 7.0, 5.0),
        CustomLoad("hoarding", POINT, 10.0, 8.0, 5.0),
    ]
    cases = custom_load_cases(model, loads)

    assert set(cases) == {DEAD, WIND, "hoarding"}
    assert _downward_total_kn(cases[DEAD]) == pytest.approx(20.0)


def test_a_load_off_the_deck_is_refused(model):
    with pytest.raises(ValueError, match="off the deck"):
        custom_load_cases(model, [CustomLoad("DL", POINT, 10.0, x_from_bearing_m=SPAN_M + 2.0, z_from_left_edge_m=4.0)])


@pytest.mark.parametrize("skew", [0.0, 0.2])
def test_a_point_load_gives_back_the_influence_surface(skew):
    """Reciprocity: the girder's moment under P at a point equals P times the surface there."""
    bridge = BridgeInput(**{**BRIDGE.__dict__, "skew": skew})
    model = build_bridge_model(bridge)
    midspan = model.mesh.stations_along_span // 2
    surface = InfluenceSolver(model.as_deck_model()).for_girder_composite_moment("m", model.midspan_element_of_girder(1))
    x_along_m, z_m = 14.7, 4.6
    cases = custom_load_cases(model, [CustomLoad("LL", POINT, 80.0, x_from_bearing_m=x_along_m, z_from_left_edge_m=z_m)])

    forces = analyze_load_case(model, cases["live"])

    assert forces[1].composite_moment_kn_m[midspan] == pytest.approx(80.0 * surface.influence_at(x_along_m + skew * z_m, z_m), rel=1e-6)


def _nodal(cases, group):
    return {node: fy for node, _, fy, *_ in cases[group].nodal_loads}


@pytest.mark.parametrize("load", [
    CustomLoad("DW", AREA, 2.5, x_from_bearing_m=3.13, z_from_left_edge_m=1.27, x_end_m=17.41, z_end_m=8.77),
    CustomLoad("DW", LINE, 3.0, x_from_bearing_m=2.21, z_from_left_edge_m=0.93, x_end_m=19.37, z_end_m=9.41),
])
def test_nodal_loads_do_not_depend_on_how_finely_a_cell_is_cut(model, load, monkeypatch):
    """#90: one piece per cell gives the same nodal loads as many."""
    import opensees_analyzer.loads.custom_loads as custom

    by_count = {}
    for count in (1, 4, 13):
        monkeypatch.setattr(custom, "PIECES_PER_MESH_CELL", count)
        by_count[count] = _nodal(custom_load_cases(model, [load]), SURFACING)
    for count in (4, 13):
        assert by_count[count].keys() == by_count[1].keys()
        for node, fy in by_count[1].items():
            assert by_count[count][node] == pytest.approx(fy, rel=1e-9, abs=1e-12)


@pytest.mark.parametrize("skew", [0.0, 0.2])
def test_a_strip_load_gives_the_integral_of_the_influence_surface(skew, monkeypatch):
    """#90 strip check: 4 to 400 cuts across a 7.5 m strip match a 2 x 2 Gauss integral of the influence surface."""
    import numpy as np
    import opensees_analyzer.loads.custom_loads as custom

    bridge = BridgeInput(**{**BRIDGE.__dict__, "skew": skew})
    model = build_bridge_model(bridge)
    midspan = model.mesh.stations_along_span // 2
    surface = InfluenceSolver(model.as_deck_model()).for_girder_composite_moment("m", model.midspan_element_of_girder(0))
    deck_width_m = float(model.mesh.width_mesh_m[-1])
    # far side of the deck from G1, where ordinates turn negative
    x0, x1, z0, z1, kpa = 4.37, 21.9, deck_width_m - 7.5 - 0.37, deck_width_m - 0.37, 3.0

    def edges(a, b, lines):
        return [a, *[line for line in lines if a < line < b], b]

    gauss = (0.5 - 0.5 / np.sqrt(3), 0.5 + 0.5 / np.sqrt(3))
    expected = 0.0
    for xa, xb in zip(*(lambda e: (e, e[1:]))(edges(x0, x1, model.mesh.length_mesh_m))):
        for za, zb in zip(*(lambda e: (e, e[1:]))(edges(z0, z1, model.mesh.width_mesh_m))):
            for gx in gauss:
                for gz in gauss:
                    along, z = xa + gx * (xb - xa), za + gz * (zb - za)
                    expected += kpa * (xb - xa) * (zb - za) / 4 * surface.influence_at(along + skew * z, z)
    ordinates = [surface.influence_at(x + skew * z, z) for x in np.linspace(x0, x1, 9) for z in np.linspace(z0, z1, 9)]
    load = CustomLoad("SIDL", AREA, kpa, x_from_bearing_m=x0, z_from_left_edge_m=z0, x_end_m=x1, z_end_m=z1)
    for cells_across in (4, 20, 100, 400):
        monkeypatch.setattr(custom, "smallest_mesh_cell_m", lambda model, n=cells_across: 7.5 / n * custom.PIECES_PER_MESH_CELL)
        forces = analyze_load_case(model, custom_load_cases(model, [load])[DEAD])
        assert forces[0].composite_moment_kn_m[midspan] == pytest.approx(expected, rel=1e-6), cells_across
    assert min(ordinates) < 0 < max(ordinates)
    print(f"skew {skew}: influence ordinates from {min(ordinates):.4f} to {max(ordinates):.4f}, M = {expected:.3f} kN m")
