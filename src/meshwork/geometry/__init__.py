"""Hybrid procedural geometry kernel exports."""

from .csg import csg_hull, csg_intersect, csg_slice, csg_subtract, csg_union
from .generators import extrude, loft, loft_along_curve, revolve, roof_gable, string_lattice, sweep, tube_along_curve
from .modifiers import deform_bend, deform_bulge, deform_taper, deform_twist, displace, shell, smooth_taubin, subdivide
from .primitives import box, capsule, cone, cylinder, decal_plate, plane, prism, sphere, torus, tube, wedge
from .sdf import SDF
from .terrain import ScatterPoint, TerrainField

__all__ = [
    "SDF",
    "ScatterPoint",
    "TerrainField",
    "box",
    "capsule",
    "cone",
    "csg_hull",
    "csg_intersect",
    "csg_slice",
    "csg_subtract",
    "csg_union",
    "cylinder",
    "decal_plate",
    "deform_bend",
    "deform_bulge",
    "deform_taper",
    "deform_twist",
    "displace",
    "extrude",
    "loft",
    "loft_along_curve",
    "plane",
    "prism",
    "revolve",
    "roof_gable",
    "shell",
    "smooth_taubin",
    "sphere",
    "string_lattice",
    "subdivide",
    "sweep",
    "torus",
    "tube",
    "tube_along_curve",
    "wedge",
]
