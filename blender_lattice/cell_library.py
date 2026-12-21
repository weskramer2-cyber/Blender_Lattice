"""Cell identifiers and labels shared by the settings and lattice engines."""

BEAM_CELLS = (
    ("CUBIC", "Cubic", "Beams along the edges of each cube", 0),
    ("BCC", "Body-Centered Cubic", "Beams from each center to its eight corners", 1),
    ("FLUORITE", "Fluorite", "Mirrored tetrahedral beam clusters", 6),
    ("CURVED_FLUORITE", "Curved Fluorite", "Arched beams in a fluorite network", 7),
    ("TORPEDO", "Torpedo", "Curved fluorite with reinforced center junctions", 8),
    ("DIAMOND", "Diamond (Beam)", "A network of four-way tetrahedral junctions", 9),
    ("CURVED_DIAMOND", "Curved Diamond", "Arched beams in a diamond network", 10),
    ("SQUARE_CELL", "Square Cell", "Square frames joined along the cube edges", 11),
    ("BUBBLE_BEAM", "Bubble Beam", "Three intersecting circular beams per cell", 12),
    ("WEAVE", "Weave", "Interlaced pairs of wave beams", 13),
    ("XYZ_CROSS", "XYZ Cross", "Axial beams with an octahedral center", 14),
    ("KELVIN", "Kelvin", "Beams along the edges of a space-filling truncated octahedron", 5),
    ("SINE_WAVE", "Sine Wave", "Crossed wave beams joined between layers", 15),
    ("PYRAMID", "Pyramid", "Two square pyramids meeting at the center", 16),
    ("TWISTED_SQUARE", "Twisted Square", "Rotated internal squares braced to the outer corners", 17),
    ("OCTET", "Octet", "Tetrahedral and octahedral beam network", 2),
    ("VORONOI", "Voronoi", "Scattered sites define an irregular 3D network of beams", 3),
)
HEX_CELLS = (
    ("X_HEX", "X-Hex", "Layered hexagons with crossed braces", 18),
    ("ROTATED_HEX", "Rotated Hex", "Hexagons with offset struts between layers", 19),
    ("TET_HEX", "Tet Hex", "Hexagons braced by alternating tetrahedral junctions", 20),
    ("HONEYCOMB", "Honeycomb", "Continuous walls around hexagonal channels", 21),
)
SURFACE_CELLS = (
    ("GYROID", "Gyroid (TPMS)", "A continuous periodic sheet with two interwoven channels", 4),
    ("TPMS_DIAMOND", "Diamond (Surface)", "A continuous diamond sheet", 22),
    ("REINFORCED_DMND", "Reinforced DMND", "Diamond sheet thickened around periodic reinforcement zones", 23),
    ("SCHWARTZ", "Schwartz", "Schwarz P sheet with adjustable X and Y weights", 24),
    ("IWP", "I-WP", "The I-WP field from the Houdini lattice library", 25),
    ("NEOVIUS", "Neovius", "A periodic sheet with wide cavities and narrow throats", 26),
    ("LIDINOID", "Lidinoid", "A periodic surface with winding passages", 27),
    ("FISCHER_KS", "Fischer-KS", "A periodic surface with alternating saddle junctions", 28),
    ("DM3", "DM3", "A diamond surface folded with absolute sine terms", 29),
    ("HOLEY_DM3", "Holey DM3", "DM3 blended with Schwarz P in periodic openings", 30),
)

SHEET_CELLS = frozenset(item[0] for item in SURFACE_CELLS) | {"HONEYCOMB"}
CELL_LABELS = {item[0]: item[1] for item in BEAM_CELLS + HEX_CELLS + SURFACE_CELLS}
GRID_CELLS = frozenset(CELL_LABELS) - SHEET_CELLS - {"VORONOI"}

# Blender stores the number in .blend files. The original six IDs are permanent.
CELL_ITEMS = tuple(
    item
    for label, cells in (("Beam", BEAM_CELLS), ("Hex", HEX_CELLS), ("Surface", SURFACE_CELLS))
    for item in (("", label, "", 0), *cells)
)
