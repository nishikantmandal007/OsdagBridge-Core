"""Issue #90: custom point, line and area loads from the Custom Load tab reach the analysis."""
import copy
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from opensees_analyzer.utils.constants import AREA, LINE, POINT

sys.path.insert(0, str(Path(__file__).parents[1] / "integration"))
from analyzer_helper import supported_input  # noqa: E402
from osdagbridge_core.utils import common as C  # noqa: E402
from osdagbridge_core.bridge_types.plate_girder.plategirderbridge import PlateGirderBridge  # noqa: E402
from osdagbridge_core.solvers.opensees_analyzer.bridge_input import custom_loads  # noqa: E402

POINT_ROW = {"load_case": "SIDL", "load_type": "Point", "magnitude": "100", "point_left": "1.2", "point_bearing": "17.5"}
LINE_ROW = {"load_case": "DL", "load_type": "Line", "magnitude": "10", "line_left_start": "0.5", "line_left_end": "0.5",
            "line_bearing_start": "0", "line_bearing_end": "35"}
AREA_ROW = {"load_case": "DW", "load_type": "Area", "magnitude": "2.5", "line_left_start": "1", "line_left_end": "3",
            "line_bearing_start": "5", "line_bearing_end": "15"}


def test_the_tabs_rows_become_the_analyzers_loads():
    point, line, area = custom_loads({C.KEY_CUSTOM_LOADS: [POINT_ROW, LINE_ROW, AREA_ROW]})

    assert (point.group, point.shape, point.magnitude, point.x_from_bearing_m, point.z_from_left_edge_m) == ("dead", POINT, 100.0, 17.5, 1.2)
    assert (line.group, line.shape, line.magnitude) == ("dead", LINE, 10.0)
    assert (line.x_from_bearing_m, line.x_end_m, line.z_from_left_edge_m, line.z_end_m) == (0.0, 35.0, 0.5, 0.5)
    assert (area.group, area.shape, area.magnitude) == ("surfacing", AREA, 2.5)
    assert (area.x_from_bearing_m, area.x_end_m, area.z_from_left_edge_m, area.z_end_m) == (5.0, 15.0, 1.0, 3.0)


def test_no_rows_no_loads():
    assert custom_loads({}) == custom_loads({C.KEY_CUSTOM_LOADS: []}) == []


@pytest.mark.parametrize("change, says", [
    ({"load_case": "Custom", "custom_load_case_name": "Hoarding"}, "no IRC:6 Annex B factors"),
    ({"load_case": "WL"}, "not combined"),
    ({"load_case": "EL"}, "not combined"),
    ({"load_case": "TL"}, "not combined"),
    ({"load_type": "Patch"}, "Point, Line or Area"),
    ({"magnitude": "0"}, "greater than zero"),
    ({"magnitude": "-5"}, "greater than zero"),
    ({"magnitude": ""}, "not a number"),
    ({"magnitude": "nan"}, "not a number"),
    ({"point_left": "inf"}, "not a number"),
])
def test_a_load_the_analysis_cannot_follow_is_refused(change, says):
    with pytest.raises(ValueError, match=says):
        custom_loads({C.KEY_CUSTOM_LOADS: [{**POINT_ROW, **change}]})


@pytest.mark.parametrize("row, says", [
    ({**AREA_ROW, "line_bearing_end": "5"}, "each end beyond its start"),
    ({**AREA_ROW, "line_left_end": "0.5"}, "each end beyond its start"),
    ({**LINE_ROW, "line_bearing_end": "0"}, "two different end points"),
])
def test_a_shapeless_line_or_area_is_refused(row, says):
    with pytest.raises(ValueError, match=says):
        custom_loads({C.KEY_CUSTOM_LOADS: [row]})


def design(d):
    b = PlateGirderBridge()
    b.set_input(d)
    from osdagbridge_core.solvers.opensees_analyzer import analysis_engine
    with patch.object(analysis_engine, "solve_in_own_process", wraps=analysis_engine.solve_in_own_process) as solve:
        b.design()
    return b, solve.call_args.kwargs


def test_a_sidl_point_load_over_g1_raises_its_uls_moment_by_its_factored_effect():
    """End to end: 100 kN SIDL over G1 at midspan raises its ULS moment by 1.35 x 100 x the influence ordinate."""
    from opensees_analyzer.analysis.influence_surface import InfluenceSolver
    from opensees_analyzer.builder.assembly import build_bridge_model

    base, base_kwargs = design(supported_input())
    engine = base.grillage_model
    model = build_bridge_model(engine.bridge_input)
    x_m, z_m = engine.bridge_input.span_m / 2, float(model.mesh.width_mesh_m[0]) + engine.bridge_input.deck.overhang_m
    surface = InfluenceSolver(model.as_deck_model()).for_girder_composite_moment("m", model.midspan_element_of_girder(0))
    ordinate_m = surface.influence_at(x_m, z_m)

    d = copy.deepcopy(supported_input())
    d[C.KEY_CUSTOM_LOADS] = [{**POINT_ROW, "point_bearing": f"{x_m}", "point_left": f"{z_m}"}]
    loaded, loaded_kwargs = design(d)

    assert base_kwargs["custom_loads"] == []
    [load] = loaded_kwargs["custom_loads"]
    assert (load.group, load.magnitude, load.x_from_bearing_m, load.z_from_left_edge_m) == ("dead", 100.0, x_m, z_m)
    rise = loaded.grillage_model.per_girder_demands["G1"].Mu_kNm - engine.per_girder_demands["G1"].Mu_kNm
    print(f"G1 Mu {engine.per_girder_demands['G1'].Mu_kNm:.1f} -> {loaded.grillage_model.per_girder_demands['G1'].Mu_kNm:.1f} kN m; "
          f"rise {rise:.2f}, expected 1.35 x 100 x {ordinate_m:.4f} = {1.35 * 100 * ordinate_m:.2f}")
    assert rise == pytest.approx(1.35 * 100.0 * ordinate_m, rel=0.02)


def test_the_report_lists_the_custom_loads():
    """Chapter 3 shows each Custom Load row with its unit and span, and no table without rows."""
    from osdagbridge_core.reports.chap3 import ch3_loads
    d = {**supported_input(), C.KEY_CUSTOM_LOADS: [POINT_ROW, LINE_ROW, AREA_ROW]}
    tex = ch3_loads(d, {})
    assert "Custom Loads" in tex and "100 kN" in tex and "10 kN/m" in tex and r"2.5 kN/m\textsuperscript{2}" in tex
    assert "1 -- 3" in tex and "5 -- 15" in tex
    assert "Custom Loads" not in ch3_loads(supported_input(), {})
