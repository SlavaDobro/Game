"""Cars for Dolina: three original sedans in the spirit of everyday Russian cars of three eras
(a boxy 1980s saloon, a wedge-shaped 1990s saloon, a modern budget saloon). No badges, names
or logos: the shapes are drawn from proportions, not copied.

Run headless (does not touch any open scene):
    blender -b --factory-startup -P tools/blender/cars_generate.py

How a car is built:
  1. The lower body is lofted along the car from cross-sections whose width, sill and top
     heights follow side-view tables (hood, cowl, belt line, trunk deck, nose and tail shape).
     Wheel arches are cut with booleans.
  2. The greenhouse is a second loft from the belt line to the roof: windscreen, side windows
     with pillars, rear window. Glass areas are inset to give window frames.
  3. Lights, grilles, number plates, door gaps, handles and mouldings are "decals": small grids
     ray-cast onto the body so they follow its curves. Bumpers and mirrors are separate blocks.
  4. Wheels (tyre, rim with spokes, hub) are separate objects so the game can spin them.
  5. Every face gets a colour from one small palette texture (colour + roughness/metal), so all
     cars share one material: a crowd of cars costs one draw call per car mesh, and paint colours
     are swapped in the game by moving UVs between the paint swatches.

Produces:
    assets/models/cars/<key>.glb           Body + Wheel_FL/FR/RL/RR (no materials)
    assets/models/cars/cars.txt            "<key> <wheel radius> <length> <paint>" per car
    assets/textures/cars/palette.png       base colour swatches (row 0 = paints)
    assets/textures/cars/palette_mr.png    G = roughness, B = metallic (glTF layout)
    art/cars.blend                         the generated scene
    docs/cars_blender.png                  preview (skip with `-- --no-render`)
"""

import math
import os
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT_MODELS = os.path.join(ROOT, "assets", "models", "cars")
OUT_TEX = os.path.join(ROOT, "assets", "textures", "cars")
OUT_BLEND = os.path.join(ROOT, "art", "cars.blend")
OUT_PNG = os.path.join(ROOT, "docs", "cars_blender.png")

# --------------------------------------------------------------------------------------------
# Palette
# --------------------------------------------------------------------------------------------

SUBDIV = 1  # body smoothing level; 2 looks marginally softer at four times the triangles
GRID = 8  # swatches per row
CELL = 32  # pixels per swatch

# name: (column, row, sRGB colour, roughness, metallic)
SWATCHES = {
    # Row 0: paints. The game recolours a car by moving its paint UVs along this row.
    "white": (0, 0, (0.90, 0.90, 0.88), 0.22, 0.0),
    "beige": (1, 0, (0.71, 0.69, 0.64), 0.3, 0.35),
    "silver": (2, 0, (0.76, 0.77, 0.78), 0.28, 0.5),
    "cherry": (3, 0, (0.42, 0.04, 0.07), 0.25, 0.45),
    "blue": (4, 0, (0.07, 0.13, 0.30), 0.25, 0.45),
    "green": (5, 0, (0.10, 0.27, 0.16), 0.22, 0.0),
    "black": (6, 0, (0.025, 0.025, 0.03), 0.2, 0.0),
    "sky": (7, 0, (0.42, 0.58, 0.74), 0.22, 0.0),
    # Row 1: materials.
    "glass": (0, 1, (0.035, 0.045, 0.055), 0.04, 0.0),
    "trim": (1, 1, (0.02, 0.02, 0.022), 0.3, 0.0),
    "plastic": (2, 1, (0.04, 0.04, 0.04), 0.7, 0.0),
    "rubber": (3, 1, (0.03, 0.03, 0.03), 0.92, 0.0),
    "chrome": (4, 1, (0.92, 0.92, 0.92), 0.12, 1.0),
    "alloy": (5, 1, (0.78, 0.79, 0.80), 0.3, 1.0),
    "hub": (6, 1, (0.05, 0.05, 0.055), 0.6, 0.0),
    "under": (7, 1, (0.05, 0.05, 0.05), 0.95, 0.0),
    # Row 2: lamps and details.
    "head": (0, 2, (0.85, 0.87, 0.88), 0.06, 0.7),
    "tail": (1, 2, (0.50, 0.025, 0.03), 0.1, 0.0),
    "amber": (2, 2, (0.85, 0.42, 0.04), 0.1, 0.0),
    "plate": (3, 2, (0.88, 0.88, 0.86), 0.5, 0.0),
    "grille": (4, 2, (0.03, 0.03, 0.03), 0.5, 0.0),
    "reverse": (5, 2, (0.88, 0.88, 0.88), 0.1, 0.0),
    "gray": (6, 2, (0.20, 0.20, 0.21), 0.65, 0.0),
    "arch": (7, 2, (0.018, 0.018, 0.018), 0.95, 0.0),
}
NAMES = list(SWATCHES)
PAINT = "paint"  # placeholder for the car's own paint, resolved per car


def write_palette():
    size = GRID * CELL
    col = np.zeros((size, size, 4), dtype=np.float32)
    mr = np.zeros((size, size, 4), dtype=np.float32)
    col[..., 3] = mr[..., 3] = 1.0
    for _, (cx, cy, rgb, rough, metal) in SWATCHES.items():
        # Blender image rows start at the bottom; row 0 of the palette is the top one.
        y0 = size - (cy + 1) * CELL
        x0 = cx * CELL
        # Byte images take their pixels in their own colour space, so sRGB values go in as they are.
        col[y0:y0 + CELL, x0:x0 + CELL, :3] = rgb
        mr[y0:y0 + CELL, x0:x0 + CELL, 1] = rough
        mr[y0:y0 + CELL, x0:x0 + CELL, 2] = metal
    os.makedirs(OUT_TEX, exist_ok=True)
    images = []
    for name, px, space in (("palette", col, "sRGB"), ("palette_mr", mr, "Non-Color")):
        img = bpy.data.images.new(name, size, size, alpha=False, float_buffer=False)
        img.colorspace_settings.name = space
        img.pixels.foreach_set(px.ravel())
        img.filepath_raw = os.path.join(OUT_TEX, name + ".png")
        img.file_format = "PNG"
        img.save()
        images.append(img)
    return images


def palette_material(images):
    col, mr = images
    mat = bpy.data.materials.new("CarPalette")
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    t1 = nt.nodes.new("ShaderNodeTexImage")
    t1.image = col
    t1.interpolation = "Closest"
    t2 = nt.nodes.new("ShaderNodeTexImage")
    t2.image = mr
    t2.interpolation = "Closest"
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(t1.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(t2.outputs["Color"], sep.inputs["Color"])
    nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
    nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])
    return mat


# --------------------------------------------------------------------------------------------
# Car designs. x runs from the tail (0) to the nose (length), y to the left, z up.
# Tables are (x, value) pairs, linearly interpolated.
# --------------------------------------------------------------------------------------------

CARS = [
    {
        # Boxy rear-drive saloon of the 1980s: flat panels, upright glass, thin pillars,
        # rectangular lamps, black bumpers. Real-world size class: 4.13 x 1.62 x 1.44 m,
        # wheelbase 2.42 m, 175/70 R13 tyres.
        "key": "classic",
        "paint": "white",
        "length": 4.13, "half_width": 0.81, "tumble": 0.035,
        "wheel_r": 0.288, "tyre_w": 0.175, "track": 1.35,
        "axles": (0.896, 3.32),
        "body_x": (0.085, 4.035),        # sheet metal; the bumpers stick out beyond
        "sill": [(0.085, 0.40), (0.25, 0.34), (3.85, 0.34), (4.035, 0.39)],
        # Height of the body's top edge: trunk lid, belt line along the doors, bonnet.
        "deck": [(0.085, 0.86), (0.14, 0.893), (1.02, 0.905), (2.72, 0.905), (3.96, 0.80), (4.035, 0.785)],
        "ends": ((0.05, 0.985), (0.05, 0.98)),   # (length, width factor) of the rounding at tail, nose
        "shoulder": 0.05, "crown": 0.018,
        # Greenhouse stations: rear-window base, roof rear, roof front, windscreen base (cowl).
        "rb": 1.02, "rr": 1.37, "rf": 2.25, "ws": 2.72,
        "roof": 1.405, "roof_crown": 0.035, "roof_w": 0.63, "roof_arc": 0.012, "screen_bulge": (0.01, 0.012),
        "c_pillar": 1.19, "b_pillar": (1.85, 1.93, PAINT),
        "frame": "trim", "creases": (1.0, 0.55, 1.0),   # ends, shoulder, glass edges
        "doors": [2.79, 1.89, 1.23],
        "lower": None,
    },
    {
        # Wedge-shaped front-drive saloon of the 1990s: low sloping nose, belt rising to a
        # high tail, raked rear window, grey bumpers and sills. Size class 4.27 x 1.68 x 1.42 m,
        # wheelbase 2.49 m.
        "key": "wedge",
        "paint": "silver",
        "length": 4.265, "half_width": 0.84, "tumble": 0.06,
        "wheel_r": 0.29, "tyre_w": 0.175, "track": 1.40,
        "axles": (0.943, 3.435),
        "body_x": (0.0, 4.265),
        "sill": [(0.0, 0.43), (0.20, 0.34), (0.55, 0.30), (3.88, 0.30), (4.16, 0.32), (4.265, 0.42)],
        "deck": [(0.0, 0.93), (0.10, 0.985), (0.62, 1.0), (2.86, 0.905), (3.92, 0.75), (4.16, 0.69), (4.265, 0.62)],
        "ends": ((0.22, 0.90), (0.34, 0.84)),
        "shoulder": 0.07, "crown": 0.03,
        "rb": 0.62, "rr": 1.22, "rf": 2.14, "ws": 2.86,
        "roof": 1.38, "roof_crown": 0.045, "roof_w": 0.60, "roof_arc": 0.03, "screen_bulge": (0.03, 0.025),
        "c_pillar": 1.30, "b_pillar": (1.86, 1.94, "trim"),
        "frame": "trim", "creases": (0.35, 0.35, 0.8),
        "doors": [2.86, 1.90, 1.21],
        "lower": ("gray", 0.43, None),
    },
    {
        # Modern budget saloon: tall body with a strong shoulder line, raked windscreen,
        # high boot, swept lamps, trapezoid grille. Size class 4.28 x 1.70 x 1.50 m,
        # wheelbase 2.48 m, 185/60 R15 tyres.
        "key": "modern",
        "paint": "beige",
        "length": 4.28, "half_width": 0.85, "tumble": 0.075,
        "wheel_r": 0.302, "tyre_w": 0.185, "track": 1.43,
        "axles": (0.984, 3.46),
        "body_x": (0.0, 4.28),
        "sill": [(0.0, 0.45), (0.20, 0.36), (0.58, 0.33), (3.92, 0.33), (4.18, 0.32), (4.28, 0.38)],
        "deck": [(0.0, 0.99), (0.10, 1.055), (0.72, 1.075), (2.95, 1.0), (3.96, 0.88), (4.17, 0.82), (4.28, 0.74)],
        "ends": ((0.26, 0.90), (0.38, 0.82)),
        "shoulder": 0.12, "crown": 0.035,
        "rb": 0.72, "rr": 1.28, "rf": 2.16, "ws": 2.95,
        "roof": 1.465, "roof_crown": 0.045, "roof_w": 0.62, "roof_arc": 0.035, "screen_bulge": (0.035, 0.03),
        "c_pillar": 1.36, "b_pillar": (1.88, 1.97, "trim"),
        "frame": "trim", "creases": (0.3, 0.6, 0.8),
        "doors": [2.94, 1.93, 1.25],
        "lower": ("plastic", 0.40, (0.6, 3.7)),
    },
]


def interp(table, x):
    if x <= table[0][0]:
        return table[0][1]
    for (x0, v0), (x1, v1) in zip(table, table[1:]):
        if x <= x1:
            t = (x - x0) / max(x1 - x0, 1e-6)
            return v0 + (v1 - v0) * t
    return table[-1][1]


def mat_index(name, car):
    return NAMES.index(car["paint"] if name == PAINT else name)


def new_object(name, bm):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    for n in NAMES:
        me.materials.append(MATS[n])
    return obj


def lerp2(a, b, t):
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)


# --------------------------------------------------------------------------------------------
# Body: one subdivision-surface cage lofted through cross-sections
# --------------------------------------------------------------------------------------------
#
# Every cross-section has the same 11 points on its right half, from the bottom centre round
# to the roof centre:
#   0 floor centre, 1 floor edge, 2 sill, 3 lower door, 4 shoulder line, 5 belt (top of the
#   door), 6 glass bottom, 7 roof rail, 8 windscreen / rear window edge, 9 roof side, 10 roof centre.
# Over the bonnet and the boot points 6-10 lie on the panel; over the cabin they make the
# greenhouse; between, they blend into the windscreen and the rear window. Faces take their
# material from the band (pair of points) and where along the car they are.

BAND_FLOOR, BAND_SILL, BAND_LOWER, BAND_SIDE, BAND_UPPER, BAND_LEDGE, BAND_GLASS, BAND_RAIL, BAND_SCREEN, BAND_ROOF = range(10)


def section(car, x):
    """Right-half cage points (y, z) of the cross-section at x."""
    x0, x1 = car["body_x"]
    w = car["half_width"]
    (lt, ft), (ln, fn) = car["ends"]
    for d, length, f in ((x - x0, lt, ft), (x1 - x, ln, fn)):
        if d < length:
            u = 1.0 - d / length
            w *= 1.0 - (1.0 - f) * u * u
    zs = interp(car["sill"], x)
    zd = interp(car["deck"], x)
    tumble = car["tumble"] * w / car["half_width"]
    drop = min(car["shoulder"], (zd - zs) * 0.28)
    zsh = zd - drop
    pts = [
        (0.0, zs + 0.03),
        (w - 0.11, zs + 0.005),
        (w - 0.012, zs + 0.04),
        (w, zs + (zsh - zs) * 0.4),
        (w + 0.004, zsh),
        (w - tumble, zd),
    ]
    crown = car["crown"]
    # Panel (bonnet / boot) shape of points 6-10 at the given deck height.
    def panel(z):
        return [(w - tumble - 0.04, z + crown * 0.2), (w * 0.84, z + crown * 0.5), (w * 0.78, z + crown * 0.6),
                (w * 0.42, z + crown * 0.92), (0.0, z + crown)]

    wg = w - tumble - 0.022
    wr = car["roof_w"]
    roof, rc = car["roof"], car["roof_crown"]
    rb, rr, rf, ws = car["rb"], car["rr"], car["rf"], car["ws"]

    def cabin(belt, xc):
        # The roof line arches a little from the windscreen header to the rear window header.
        u = (xc - (rr + rf) / 2) / ((rf - rr) / 2)
        rz = roof - car["roof_arc"] * u * u
        return [(wg, belt + 0.012), (wr, rz), (wr - 0.05, rz + rc * 0.3), (wr * 0.5, rz + rc * 0.88), (0.0, rz + rc)]

    def screen_base(z):
        # Where the glass meets the bonnet or boot: corners of the windscreen.
        return [(wg, z + 0.012), (wr + 0.11, z + 0.018), (wr + 0.06, z + 0.024), (w * 0.42, z + crown * 0.92 + 0.02), (0.0, z + crown + 0.02)]

    if x <= rb or x >= ws:
        top = panel(zd)
    elif rr <= x <= rf:
        top = cabin(zd, x)
    else:
        if x > rf:
            t, a_top, b_top = (x - rf) / (ws - rf), cabin(interp(car["deck"], rf), rf), screen_base(interp(car["deck"], ws))
            bulge = car["screen_bulge"][1]
        else:
            t, a_top, b_top = (rr - x) / (rr - rb), cabin(interp(car["deck"], rr), rr), screen_base(interp(car["deck"], rb))
            bulge = car["screen_bulge"][0]
        top = [lerp2(a, b, t) for a, b in zip(a_top, b_top)]
        # Glass is slightly convex between the roof and the bonnet / boot.
        lift = bulge * math.sin(math.pi * t)
        top = [top[0]] + [(y, z + lift * k) for (y, z), k in zip(top[1:], (0.5, 0.8, 1.0, 1.0))]
    return pts + top


def body_stations(car):
    x0, x1 = car["body_x"]
    keys = [x0, x0 + 0.012, x1 - 0.012, x1, car["rb"], car["rr"], car["rf"], car["ws"]]
    keys += [x0 + car["ends"][0][0] * f for f in (0.35, 0.7, 1.0)]
    keys += [x1 - car["ends"][1][0] * f for f in (0.35, 0.7, 1.0)]
    keys += [x for x, _ in car["deck"]] + [x for x, _ in car["sill"]]
    keys += [car["c_pillar"], *car["b_pillar"][:2]]
    for xa in car["axles"]:
        keys += [xa - 0.42, xa, xa + 0.42]
    n = round((x1 - x0) / 0.22)
    keys += [x0 + (x1 - x0) * i / n for i in range(n + 1)]
    xs = sorted(set(round(min(max(k, x0), x1), 4) for k in keys))
    out = [xs[0]]
    for x in xs[1:]:
        if x - out[-1] > 0.01:
            out.append(x)
    if out[-1] != x1:
        out[-1] = x1
    return out


def body_material(car, band, c):
    x = c.x
    if band <= BAND_FLOOR or c.z < interp(car["sill"], x) + 0.012:
        return "under"
    lower = car["lower"]
    if lower and c.z < lower[1] and band <= BAND_SIDE:
        span = lower[2]
        if span is None or not (span[0] < x < span[1]):
            return lower[0]
    rb, rr, rf, ws = car["rb"], car["rr"], car["rf"], car["ws"]
    inside = rb < x < ws
    if band == BAND_GLASS and inside:
        a, b, m = car["b_pillar"]
        if a <= x <= b:
            return m
        if x < car["c_pillar"]:
            return PAINT
        return "glass"
    if band in (BAND_ROOF,) and inside and (x > rf or x < rr):
        return "glass"
    if band == BAND_SCREEN and inside and (x > rf or x < rr):
        return "glass"
    return PAINT


def body_shell(car):
    bm = bmesh.new()
    crease = bm.edges.layers.float.new("crease_edge")
    xs = body_stations(car)
    rings = []
    m = 11
    for x in xs:
        half = section(car, x)
        ring = [(x, y, z) for y, z in half] + [(x, -y, z) for y, z in reversed(half[1:-1])]
        rings.append([bm.verts.new(p) for p in ring])
    n = len(rings[0])
    for j in range(len(rings) - 1):
        for i in range(n):
            quad = (rings[j][i], rings[j][(i + 1) % n], rings[j + 1][(i + 1) % n], rings[j + 1][i])
            f = bm.faces.new(quad)
            band = i if i < m - 1 else n - i - 1
            f.material_index = mat_index(body_material(car, band, f.calc_center_median()), car)
    caps = []
    for ring in (rings[0], rings[-1]):
        f = bm.faces.new(ring)
        f.material_index = mat_index(PAINT if car["lower"] is None else PAINT, car)
        caps.append(f)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    ends, shoulder, glass = car["creases"]
    for f in caps:
        for e in f.edges:
            e[crease] = ends
    # Longitudinal edges along the shoulder line and the belt.
    for ring_a, ring_b in zip(rings, rings[1:]):
        for i, value in ((4, shoulder), (5, shoulder * 0.8)):
            for k in (i, n - i):
                e = bm.edges.get((ring_a[k % n], ring_b[k % n]))
                if e:
                    e[crease] = value
    # Edges between different materials (window outlines, cladding) stay crisp.
    for e in bm.edges:
        if len(e.link_faces) == 2 and e.link_faces[0].material_index != e.link_faces[1].material_index:
            e[crease] = max(e[crease], glass)
    for f in bm.faces:
        f.smooth = True
    obj = new_object("Body", bm)
    sub = obj.modifiers.new("Subdivision", "SUBSURF")
    sub.levels = sub.render_levels = SUBDIV
    sub.use_creases = True
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.modifier_apply(modifier=sub.name)
    return obj


def window_seals(obj, car):
    """Inset the glass so every window gets a rubber seal (or a bright frame)."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    glass_i = NAMES.index("glass")
    glass = [f for f in bm.faces if f.material_index == glass_i]
    res = bmesh.ops.inset_region(bm, faces=glass, thickness=0.018, depth=-0.005, use_even_offset=True)
    for f in res["faces"]:
        f.material_index = NAMES.index(car["frame"])
    bm.to_mesh(obj.data)
    bm.free()


def wheel_cutter(car):
    from mathutils import Euler
    bm = bmesh.new()
    r = car["wheel_r"] + 0.04
    for xa in car["axles"]:
        geom = bmesh.ops.create_cone(bm, cap_ends=True, segments=48, radius1=r, radius2=r, depth=2.4)
        m = Euler((math.radians(90), 0, 0)).to_matrix().to_4x4()
        bmesh.ops.transform(bm, matrix=m, verts=geom["verts"])
        bmesh.ops.translate(bm, vec=Vector((xa, 0, car["wheel_r"] + 0.012)), verts=geom["verts"])
    for f in bm.faces:
        f.material_index = NAMES.index("arch")
    return new_object("Cutter", bm)


def arch_lips(car, bm):
    """A rolled lip round each wheel opening, standing a few millimetres proud of the body."""
    r_in = car["wheel_r"] + 0.05
    for xa in car["axles"]:
        for sgn in (1, -1):
            pts_in, pts_out = [], []
            for k in range(25):
                a = math.radians(-12 + 204 * k / 24)
                d = Vector((math.cos(a), 0, math.sin(a)))
                c = Vector((xa, 0, car["wheel_r"] + 0.02))
                p_in = c + d * r_in
                p_out = c + d * (r_in + 0.03)
                y_in = section_y(car, p_in.x, p_in.z) + 0.004
                y_out = section_y(car, p_out.x, p_out.z) + 0.006
                pts_in.append(bm.verts.new((p_in.x, sgn * y_in, p_in.z)))
                pts_out.append(bm.verts.new((p_out.x, sgn * y_out, p_out.z)))
            for k in range(24):
                f = bm.faces.new((pts_in[k], pts_in[k + 1], pts_out[k + 1], pts_out[k]))
                f.normal_update()
                if f.normal.y * sgn < 0:
                    f.normal_flip()
                f.material_index = mat_index(car["lower"][0] if car["key"] == "wedge" else PAINT, car)
                f.smooth = True


def section_y(car, x, z):
    """Half width of the body side at (x, z), from the cage (good enough for small trims)."""
    pts = section(car, x)[:6]
    for (y0, z0), (y1, z1) in zip(pts, pts[1:]):
        if min(z0, z1) <= z <= max(z0, z1) and abs(z1 - z0) > 1e-4:
            return y0 + (y1 - y0) * (z - z0) / (z1 - z0)
    return pts[4][0]


# --------------------------------------------------------------------------------------------
# Decals: grids ray-cast onto the body
# --------------------------------------------------------------------------------------------

class Decals:
    def __init__(self, body):
        dg = bpy.context.evaluated_depsgraph_get()
        self.bvh = BVHTree.FromObject(body, dg)
        self.bm = bmesh.new()

    def project(self, corners, origin, u, v, ray, name, offset=0.004, cell=0.03, car=None):
        """`corners`: four (a, b) plane coordinates (counter-clockwise), mapped through
        origin + u*a + v*b and cast along `ray`."""
        (a0, b0), (a1, b1), (a2, b2), (a3, b3) = corners
        span_u = max(abs(a1 - a0), abs(a2 - a3), abs(b1 - b0), abs(b2 - b3))
        span_v = max(abs(b3 - b0), abs(b2 - b1), abs(a3 - a0), abs(a2 - a1))
        nu = max(1, math.ceil(span_u / cell))
        nv = max(1, math.ceil(span_v / cell))
        grid = {}
        for i in range(nu + 1):
            for j in range(nv + 1):
                s, t = i / nu, j / nv
                a = (a0 * (1 - s) + a1 * s) * (1 - t) + (a3 * (1 - s) + a2 * s) * t
                b = (b0 * (1 - s) + b1 * s) * (1 - t) + (b3 * (1 - s) + b2 * s) * t
                q = origin + u * a + v * b
                hit, normal, _, _ = self.bvh.ray_cast(q, ray, 4.0)
                if hit is None or normal.dot(-ray) < 0.25:
                    continue
                grid[i, j] = (self.bm.verts.new(hit + normal * offset), normal)
        idx = mat_index(name, car)
        for i in range(nu):
            for j in range(nv):
                quad = [grid.get(k) for k in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))]
                if None in quad:
                    continue
                f = self.bm.faces.new([q[0] for q in quad])
                f.normal_update()
                if f.normal.dot(quad[0][1]) < 0:
                    f.normal_flip()
                f.material_index = idx
                f.smooth = True

    def front(self, car, corners, name, mirror=True, **kw):
        origin = Vector((car["length"] + 0.6, 0, 0))
        u, v, ray = Vector((0, 1, 0)), Vector((0, 0, 1)), Vector((-1, 0, 0))
        self._both(corners, origin, u, v, ray, name, mirror, car, **kw)

    def rear(self, car, corners, name, mirror=True, **kw):
        origin = Vector((-0.6, 0, 0))
        u, v, ray = Vector((0, 1, 0)), Vector((0, 0, 1)), Vector((1, 0, 0))
        self._both(corners, origin, u, v, ray, name, mirror, car, **kw)

    def side(self, car, corners, name, **kw):
        for sgn in (1, -1):
            origin = Vector((0, 2.0 * sgn, 0))
            self.project(corners, origin, Vector((1, 0, 0)), Vector((0, 0, 1)), Vector((0, -sgn, 0)), name, car=car, **kw)

    def top(self, car, corners, name, mirror=False, **kw):
        origin = Vector((0, 0, 3.0))
        u, v, ray = Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, -1))
        self.project(corners, origin, u, v, ray, name, car=car, **kw)

    def _both(self, corners, origin, u, v, ray, name, mirror, car, **kw):
        self.project(corners, origin, u, v, ray, name, car=car, **kw)
        if mirror:
            flipped = [(-a, b) for a, b in corners]
            self.project(flipped, origin, u, v, ray, name, car=car, **kw)


def rect(y0, y1, z0, z1):
    return [(y0, z0), (y1, z0), (y1, z1), (y0, z1)]


def add_box(bm, centre, size, name, car, bevel=0.0):
    before = set(bm.faces)
    geom = bmesh.ops.create_cube(bm, size=1.0)
    verts = geom["verts"]
    bmesh.ops.scale(bm, vec=Vector(size), verts=verts)
    bmesh.ops.translate(bm, vec=Vector(centre), verts=verts)
    if bevel > 0:
        edges = list({e for v in verts for e in v.link_edges})
        bmesh.ops.bevel(bm, geom=edges, offset=bevel, segments=2, affect="EDGES", profile=0.5)
    for f in bm.faces:
        if f not in before:
            f.material_index = mat_index(name, car)
            f.smooth = True


def details(car, body):
    """Lamps, grille, plates, door gaps, handles, mouldings, bumpers and mirrors."""
    d = Decals(body)
    key, L = car["key"], car["length"]
    belt = interp(car["deck"], 2.0)
    if key == "classic":
        # Rectangular headlamps in bright surrounds, amber corner lamps, a wide black grille.
        d.front(car, rect(0.36, 0.70, 0.56, 0.75), "chrome", offset=0.003)
        d.front(car, rect(0.38, 0.62, 0.575, 0.735), "head", offset=0.006)
        d.front(car, rect(0.625, 0.69, 0.575, 0.735), "amber", offset=0.006)
        d.front(car, rect(-0.35, 0.35, 0.55, 0.755), "grille", mirror=False, offset=0.004)
        for z in (0.585, 0.625, 0.665, 0.705):
            d.front(car, rect(-0.34, 0.34, z, z + 0.008), "plastic", mirror=False, offset=0.007)
        # Tail lamps: red, amber, reverse segments across the panel.
        d.rear(car, rect(0.30, 0.76, 0.56, 0.76), "chrome", offset=0.003)
        d.rear(car, rect(0.58, 0.745, 0.575, 0.745), "tail", offset=0.006)
        d.rear(car, rect(0.45, 0.575, 0.575, 0.745), "amber", offset=0.006)
        d.rear(car, rect(0.32, 0.445, 0.575, 0.745), "reverse", offset=0.006)
        d.rear(car, rect(-0.26, 0.26, 0.60, 0.72), "plate", mirror=False, offset=0.006)
        # Bright belt moulding and a black rubbing strip along the doors.
        d.side(car, rect(0.25, 3.85, 0.535, 0.575), "plastic", offset=0.006, cell=0.05)
        d.side(car, rect(0.25, 3.85, 0.548, 0.556), "chrome", offset=0.009, cell=0.05)
        d.side(car, rect(1.10, 2.74, belt - 0.022, belt - 0.008), "chrome", offset=0.005, cell=0.05)
        d.side(car, rect(3.64, 3.70, 0.70, 0.725), "amber", offset=0.005)
    elif key == "wedge":
        # Slim slanted headlamps, a narrow grille slot, amber lamps in the bumper.
        d.front(car, [(0.30, 0.575), (0.74, 0.555), (0.74, 0.625), (0.30, 0.655)], "head", offset=0.006)
        d.front(car, [(0.29, 0.565), (0.755, 0.545), (0.755, 0.635), (0.29, 0.665)], "trim", offset=0.003)
        d.front(car, rect(-0.27, 0.27, 0.585, 0.635), "grille", mirror=False, offset=0.005)
        d.front(car, rect(-0.27, 0.27, 0.605, 0.612), "chrome", mirror=False, offset=0.007)
        d.front(car, rect(0.50, 0.70, 0.455, 0.49), "amber", offset=0.005)
        d.front(car, rect(-0.26, 0.26, 0.43, 0.54), "plate", mirror=False, offset=0.006)
        d.front(car, rect(-0.55, 0.55, 0.345, 0.40), "grille", mirror=False, offset=0.004)
        d.rear(car, [(0.40, 0.76), (0.78, 0.74), (0.80, 0.90), (0.40, 0.90)], "tail", offset=0.006)
        d.rear(car, rect(0.40, 0.52, 0.76, 0.83), "reverse", offset=0.008)
        d.rear(car, rect(0.40, 0.52, 0.83, 0.90), "amber", offset=0.008)
        d.rear(car, rect(-0.26, 0.26, 0.63, 0.745), "plate", mirror=False, offset=0.006)
        d.side(car, rect(3.70, 3.76, 0.66, 0.68), "amber", offset=0.005)
    else:
        # Big swept headlamps, a black trapezoid grille, a lower intake.
        d.front(car, [(0.36, 0.665), (0.80, 0.72), (0.80, 0.80), (0.40, 0.765)], "trim", offset=0.003)
        d.front(car, [(0.38, 0.675), (0.785, 0.728), (0.785, 0.79), (0.415, 0.755)], "head", offset=0.006)
        d.front(car, [(-0.36, 0.545), (0.36, 0.545), (0.30, 0.715), (-0.30, 0.715)], "grille", mirror=False, offset=0.005)
        d.front(car, [(-0.36, 0.545), (0.36, 0.545), (0.36, 0.553), (-0.36, 0.553)], "chrome", mirror=False, offset=0.008)
        d.front(car, rect(-0.26, 0.26, 0.425, 0.535), "plate", mirror=False, offset=0.007)
        d.front(car, rect(-0.50, 0.50, 0.33, 0.405), "grille", mirror=False, offset=0.004)
        d.front(car, rect(0.58, 0.70, 0.40, 0.45), "head", offset=0.006)
        d.rear(car, [(0.48, 0.80), (0.82, 0.79), (0.82, 0.95), (0.52, 0.97)], "tail", offset=0.006)
        d.rear(car, rect(0.52, 0.62, 0.82, 0.88), "reverse", offset=0.008)
        d.rear(car, rect(-0.26, 0.26, 0.66, 0.775), "plate", mirror=False, offset=0.006)
        d.rear(car, rect(-0.60, 0.60, 0.36, 0.42), "plastic", mirror=False, offset=0.004)
        d.side(car, rect(3.74, 3.80, 0.74, 0.76), "amber", offset=0.005)

    # Door gaps, sills to the belt; door handles.
    z_low = interp(car["sill"], 2.0) + 0.03
    for x in car["doors"]:
        d.side(car, rect(x - 0.003, x + 0.003, z_low, belt - 0.005), "trim", offset=0.002, cell=0.04)
    d.side(car, rect(car["doors"][2], car["doors"][0], z_low, z_low + 0.006), "trim", offset=0.002, cell=0.05)
    for x in car["doors"][1:]:
        handle = "chrome" if key == "classic" else ("gray" if key == "wedge" else PAINT)
        d.side(car, rect(x + 0.06, x + 0.18, belt - 0.085, belt - 0.06), handle, offset=0.008)
    # Bonnet and boot lid gaps.
    ws, rw = car["ws"], car["rb"]
    hw = car["half_width"]
    d.top(car, rect(ws - 0.06, ws - 0.054, -hw + 0.08, hw - 0.08), "trim", offset=0.002, cell=0.05)
    d.top(car, rect(rw - 0.05, rw - 0.044, -hw + 0.12, hw - 0.12), "trim", offset=0.002, cell=0.05)

    bm = d.bm
    # Bumpers (the classic car's are separate black blocks) and mirrors.
    if key == "classic":
        x0, x1 = car["body_x"]
        for xc in (x1 + 0.04, x0 - 0.04):
            add_box(bm, (xc, 0, 0.42), (0.13, 1.64, 0.14), "plastic", car, bevel=0.025)
            add_box(bm, (xc + (0.068 if xc > 2 else -0.068), 0, 0.455), (0.008, 1.5, 0.025), "gray", car)
            # Plate on the front bumper.
            if xc > 2:
                add_box(bm, (xc + 0.068, 0, 0.405), (0.006, 0.52, 0.11), "plate", car)
    side = car["half_width"] - car["tumble"]
    for sgn in (1, -1):
        zb = interp(car["deck"], ws - 0.16)
        add_box(bm, (ws - 0.16, sgn * (side + 0.06), zb + 0.07), (0.06, 0.13, 0.085), "plastic" if key != "modern" else PAINT, car, bevel=0.02)
        add_box(bm, (ws - 0.17, sgn * (side + 0.0), zb + 0.035), (0.05, 0.05, 0.04), "plastic", car)
    return new_object("Details", bm)


# --------------------------------------------------------------------------------------------
# Wheels
# --------------------------------------------------------------------------------------------

def wheel(car, name, pos, side):
    """Tyre with a rim; the axle along y, `side` +1 for left wheels (outer face +y)."""
    r, w = car["wheel_r"], car["tyre_w"]
    rim = r * 0.62
    n = 32
    bm = bmesh.new()

    def ring(radius, axial):
        return [bm.verts.new((math.cos(2 * math.pi * k / n) * radius, axial * side, math.sin(2 * math.pi * k / n) * radius)) for k in range(n)]

    def bridge(a, b, mat, mask=None):
        for k in range(n):
            if mask and not mask(k):
                continue
            f = bm.faces.new((a[k], a[(k + 1) % n], b[(k + 1) % n], b[k]))
            f.material_index = mat_index(mat, car)
            f.smooth = True

    h = w / 2
    tyre = [(rim, -h + 0.01), (r - 0.04, -h), (r - 0.012, -h + 0.018), (r, -h + 0.045), (r, h - 0.045),
            (r - 0.012, h - 0.018), (r - 0.04, h), (rim, h - 0.01)]
    rings = [ring(rr, a) for rr, a in tyre]
    for a, b in zip(rings, rings[1:]):
        bridge(a, b, "rubber")
    # Outer face of the rim: lip, spokes with dark gaps, hub.
    face = h - 0.025
    spokes = {"classic": (6, 0.75), "wedge": (5, 0.55), "modern": (10, 0.5)}[car["key"]]
    lip = ring(rim, face + 0.005)
    bridge(rings[-1], lip, "alloy")
    inner = ring(rim - 0.022, face)
    bridge(lip, inner, "alloy")
    hub_r = rim * 0.32
    spoke_out = ring(rim - 0.03, face - 0.004)
    bridge(inner, spoke_out, "alloy")
    count, share = spokes
    period = n / count
    is_spoke = lambda k: ((k + 0.5) % period) / period < share
    hub_ring = ring(hub_r, face + 0.004)
    bridge(spoke_out, hub_ring, "alloy", mask=is_spoke)
    deep_out = ring(rim - 0.03, face - 0.05)
    deep_in = ring(hub_r, face - 0.05)
    bridge(deep_out, deep_in, "hub", mask=lambda k: not is_spoke(k))
    for k in range(n):
        if is_spoke(k) != is_spoke(k - 1):
            f = bm.faces.new((spoke_out[k], hub_ring[k], deep_in[k], deep_out[k]))
            f.material_index = mat_index("alloy", car)
        if is_spoke(k):
            continue
        for a, b in ((spoke_out, deep_out), (hub_ring, deep_in)):
            f = bm.faces.new((a[k], a[(k + 1) % n], b[(k + 1) % n], b[k]))
            f.material_index = mat_index("hub", car)
    centre = bm.verts.new((0, (face + 0.012) * side, 0))
    for k in range(n):
        f = bm.faces.new((hub_ring[k], hub_ring[(k + 1) % n], centre))
        f.material_index = mat_index("alloy" if car["key"] != "classic" else "chrome", car)
        f.smooth = True
    # Inner side, dark.
    back = bm.verts.new((0, (-h + 0.02) * side, 0))
    for k in range(n):
        f = bm.faces.new((rings[0][k], rings[0][(k + 1) % n], back))
        f.material_index = mat_index("hub", car)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    obj = new_object(name, bm)
    obj.location = pos
    return obj


# --------------------------------------------------------------------------------------------
# Assembly
# --------------------------------------------------------------------------------------------

MATS = {}


def build_car(car):
    body = body_shell(car)
    cutter = wheel_cutter(car)
    mod = body.modifiers.new("Arches", "BOOLEAN")
    mod.operation = "DIFFERENCE"
    mod.solver = "EXACT"
    mod.object = cutter
    mod.material_mode = "TRANSFER"
    bpy.context.view_layer.objects.active = body
    bpy.ops.object.modifier_apply(modifier=mod.name)
    bpy.data.objects.remove(cutter, do_unlink=True)
    window_seals(body, car)
    extra = details(car, body)
    join([body, extra])
    body.name = car["key"].capitalize()
    body.data.name = body.name
    wheels = []
    xr, xf = car["axles"]
    t = car["track"] / 2
    for name, x, y in (("Wheel_FL", xf, t), ("Wheel_FR", xf, -t), ("Wheel_RL", xr, t), ("Wheel_RR", xr, -t)):
        wheels.append(wheel(car, name, (x, y, car["wheel_r"]), 1 if y > 0 else -1))
    # Origin on the ground under the middle of the car.
    from mathutils import Matrix
    shift = Vector((-car["length"] / 2, 0, 0))
    body.data.transform(Matrix.Translation(shift))
    for w in wheels:
        w.location += shift
        w.parent = body
    for obj in [body, *wheels]:
        palette_uvs(obj)
    return body, wheels


def join(objs):
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.object.join()


def palette_uvs(obj):
    """Every face samples the middle of its swatch; then one shared material."""
    me = obj.data
    uv = me.uv_layers.new(name="UVMap")
    names = [m.name for m in me.materials]
    for poly in me.polygons:
        cx, cy = SWATCHES[names[poly.material_index]][:2]
        u, v = (cx + 0.5) / GRID, 1.0 - (cy + 0.5) / GRID
        for li in poly.loop_indices:
            uv.data[li].uv = (u, v)
    me.materials.clear()
    me.materials.append(PALETTE_MAT)


def export(body, wheels, key):
    os.makedirs(OUT_MODELS, exist_ok=True)
    bpy.ops.object.select_all(action="DESELECT")
    for o in [body, *wheels]:
        o.select_set(True)
    bpy.context.view_layer.objects.active = body
    saved = body.name
    body.name = "Body"
    bpy.ops.export_scene.gltf(
        filepath=os.path.join(OUT_MODELS, f"{key}.glb"),
        export_format="GLB",
        use_selection=True,
        export_materials="NONE",
        export_texcoords=True,
        export_normals=True,
        export_animations=False,
        export_extras=False,
    )
    body.name = saved


def render_preview(cars):
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 96
    scene.render.resolution_x, scene.render.resolution_y = 1600, 900
    world = bpy.data.worlds.new("World")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.42, 0.45, 0.5, 1)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.8
    scene.world = world
    sun = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN"))
    sun.data.energy = 3.5
    sun.data.angle = math.radians(8)
    sun.rotation_euler = (math.radians(40), math.radians(10), math.radians(140))
    scene.collection.objects.link(sun)
    area = bpy.data.objects.new("Soft", bpy.data.lights.new("Soft", "AREA"))
    area.data.energy = 2500
    area.data.size = 8
    area.location = (4, -6, 7)
    area.rotation_euler = (math.radians(50), 0, math.radians(35))
    scene.collection.objects.link(area)
    ground = bpy.data.meshes.new("Ground")
    ground.from_pydata([(-30, -30, 0), (30, -30, 0), (30, 30, 0), (-30, 30, 0)], [], [(0, 1, 2, 3)])
    g = bpy.data.objects.new("Ground", ground)
    gm = bpy.data.materials.new("Ground")
    gm.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.16, 0.16, 0.17, 1)
    gm.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.6
    g.data.materials.append(gm)
    scene.collection.objects.link(g)
    cam = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
    cam.data.lens = 55
    cam.location = (10.5, -9.0, 3.4)
    cam.rotation_euler = (math.radians(78), 0, math.radians(49))
    scene.collection.objects.link(cam)
    scene.camera = cam
    scene.render.filepath = OUT_PNG
    bpy.ops.render.render(write_still=True)


def main():
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    images = write_palette()
    global PALETTE_MAT
    PALETTE_MAT = palette_material(images)
    for name in NAMES:
        MATS[name] = bpy.data.materials.new(name)
    lines = []
    layout = [(-0.2, -3.6, 0.0), (0.0, 0.0, 0.0), (0.2, 3.6, 0.0)]
    for car, (dx, dy, _) in zip(CARS, layout):
        body, wheels = build_car(car)
        export(body, wheels, car["key"])
        tris = sum(len(p.vertices) - 2 for o in [body, *wheels] for p in o.data.polygons)
        print(f"CAR {car['key']}: {tris} triangles")
        lines.append(f"{car['key']} {car['wheel_r']:.3f} {car['length']:.3f} {car['paint']}")
        body.location = (dx, dy, 0)
    with open(os.path.join(OUT_MODELS, "cars.txt"), "w", encoding="utf-8") as f:
        f.write("# key  wheel radius (m)  length (m)  default paint; written by tools/blender/cars_generate.py\n")
        f.write("\n".join(lines) + "\n")
    for name in NAMES:
        bpy.data.materials.remove(MATS[name])
    os.makedirs(os.path.dirname(OUT_BLEND), exist_ok=True)
    if "--no-render" not in sys.argv:
        render_preview(CARS)
    bpy.ops.wm.save_as_mainfile(filepath=OUT_BLEND)


main()
