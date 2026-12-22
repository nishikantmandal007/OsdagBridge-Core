import math

import numpy as np

from opensees_analyzer.loads.load_builders import as_a_load_case, share_between_nodes
from opensees_analyzer.utils.constants import LINE, POINT, TOLERANCE_M

PIECES_PER_MESH_CELL = 4


# one load case per custom load group
def custom_load_cases(model, loads):
    forces_by_group = {}
    for load in loads:
        forces_kn = forces_by_group.setdefault(load.group, {})
        for along_m, z_m, load_kn in pieces_of(model, load):
            check_on_the_deck(model, along_m, z_m, load)
            share_between_nodes(model, along_m + model.bridge.skew * z_m, z_m, load_kn, forces_kn)
    return {group: as_a_load_case(model, forces_kn, f"custom, {group}") for group, forces_kn in forces_by_group.items()}


# the load as point pieces, cut at mesh lines so each piece's share to its cell's nodes is exact
def pieces_of(model, load):
    if load.shape == POINT:
        return [(load.x_from_bearing_m, load.z_from_left_edge_m, load.magnitude)]
    mesh = model.mesh
    piece_m = smallest_mesh_cell_m(model) / PIECES_PER_MESH_CELL
    if load.shape == LINE:
        dx_m, dz_m = load.x_end_m - load.x_from_bearing_m, load.z_end_m - load.z_from_left_edge_m
        length_m = math.hypot(dx_m, dz_m)
        # where the line crosses each mesh line, as a fraction of its length
        crossings = [(line - start) / step for start, step, lines in ((load.x_from_bearing_m, dx_m, mesh.length_mesh_m),
                                                                      (load.z_from_left_edge_m, dz_m, mesh.width_mesh_m)) if step for line in lines]
        pieces = cells_between(0.0, 1.0, piece_m / length_m if length_m else 1.0, crossings)
        # two Gauss points per piece: the share along a slanted line is quadratic
        points = [(f + side * w / (2 * math.sqrt(3)), w / 2) for f, w in pieces for side in (-1, 1)]
        return [(load.x_from_bearing_m + f * dx_m, load.z_from_left_edge_m + f * dz_m, load.magnitude * length_m * w) for f, w in points]
    along = cells_between(load.x_from_bearing_m, load.x_end_m, piece_m, mesh.length_mesh_m)
    across = cells_between(load.z_from_left_edge_m, load.z_end_m, piece_m, mesh.width_mesh_m)
    return [(x_m, z_m, load.magnitude * dx_m * dz_m) for x_m, dx_m in along for z_m, dz_m in across]


# centres and widths of pieces from..to, cut at mesh lines, none longer than piece_m
def cells_between(from_m, to_m, piece_m, mesh_lines_m=()):
    inside = sorted(line for line in mesh_lines_m if min(from_m, to_m) < line < max(from_m, to_m))
    edges = [from_m, *(inside if to_m >= from_m else inside[::-1]), to_m]
    cells = []
    for start_m, end_m in zip(edges, edges[1:]):
        count = max(1, math.ceil(abs(end_m - start_m) / piece_m))
        width_m = (end_m - start_m) / count
        cells += [(start_m + (k + 0.5) * width_m, width_m) for k in range(count)]
    return cells


# smallest mesh spacing either way
def smallest_mesh_cell_m(model):
    return float(min(np.diff(model.mesh.length_mesh_m).min(), np.diff(model.mesh.width_mesh_m).min()))


# refuse a custom load that reaches off the deck
def check_on_the_deck(model, along_m, z_m, load):
    mesh = model.mesh
    on_it = mesh.length_mesh_m[0] - TOLERANCE_M <= along_m <= mesh.length_mesh_m[-1] + TOLERANCE_M and mesh.width_mesh_m[0] - TOLERANCE_M <= z_m <= mesh.width_mesh_m[-1] + TOLERANCE_M
    if not on_it:
        raise ValueError(f"custom {load.group} {load.shape} load reaches ({along_m:.3f} m along, {z_m:.3f} m across), which is off the deck")
