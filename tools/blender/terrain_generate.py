"""Generates the source terrain for «Долина» in Blender.

Run (overwrites art/terrain.blend, including any sculpting done there):
    blender -b --factory-startup -P tools/blender/terrain_generate.py

Builds a 1024 x 1024 m terrain mesh (2 m grid) from fractal noise, carves the river along
the "River" curve, runs droplet hydraulic erosion and saves art/terrain.blend. The mesh can then
be sculpted by hand in Blender; tools/blender/terrain_export.py bakes it into the game heightmap.

Coordinates: Blender X = game X, Blender Y = -game Z, Blender Z = height. Water level is Z = 0.
"""

import math
import os
import random
import sys
import time

import bpy
import numpy as np
from mathutils import Vector
from mathutils import noise

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT_BLEND = os.path.join(ROOT, "art", "terrain.blend")

SIZE = 1024.0  # meters
RES = 513  # vertices per side (2 m spacing)
HALF = SIZE / 2
SEED = 7

# River control points in game coordinates (x, z): from the spring in the northern mountains
# (-z) down to the lake in the south (+z). The game simulates water, so the bed must fall
# steadily from BED_SOURCE to BED_MOUTH.
RIVER = [
    (-40, -365), (5, -290), (30, -220), (-15, -110), (-85, -20),
    (-90, 70), (-30, 150), (10, 240), (-35, 350), (-110, 430), (-90, 560),
]
BED_SOURCE = 24.0  # at the spring
BED_FOOT = 2.0  # where the mountain stream reaches the plain
BED_MOUTH = -2.5  # at the lake; the plain river falls only ~0.3 %, like a real lowland river
FOOT_AT = 0.28  # fraction of the river length that runs through the mountains
COAST_RADIUS = 430.0  # mean coastline distance from the center (rounded-square metric), meters
COAST_WOBBLE = 45.0  # bays and capes


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def field(fn, scale, offset=(0.0, 0.0)):
    """Evaluates a mathutils.noise function over the grid."""
    out = np.empty((RES, RES), dtype=np.float64)
    coords = np.linspace(-HALF, HALF, RES)
    for j, z in enumerate(coords):
        for i, x in enumerate(coords):
            out[j, i] = fn(Vector((x * scale + offset[0], z * scale + offset[1], 0.0)))
    return out


def normalize(a):
    lo, hi = np.percentile(a, 1), np.percentile(a, 99)
    return np.clip((a - lo) / (hi - lo), 0.0, 1.0)


def catmull_rom(points, samples_per_seg=24):
    pts = [points[0]] + list(points) + [points[-1]]
    out = []
    for k in range(1, len(pts) - 2):
        p0, p1, p2, p3 = (np.array(p, dtype=np.float64) for p in pts[k - 1:k + 3])
        for s in range(samples_per_seg):
            t = s / samples_per_seg
            t2, t3 = t * t, t * t * t
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
                              + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    out.append(np.array(points[-1], dtype=np.float64))
    return np.array(out)


def distance_to_polyline(xs, zs, poly):
    """Distance from every grid point to a polyline, and the 0..1 position along it."""
    d = np.full(xs.shape, np.inf)
    s = np.zeros(xs.shape)
    p = np.stack([xs, zs], axis=-1)
    lengths = np.linalg.norm(poly[1:] - poly[:-1], axis=-1)
    start = np.concatenate([[0.0], np.cumsum(lengths)])
    total = start[-1]
    for k, (a, b) in enumerate(zip(poly[:-1], poly[1:])):
        ab = b - a
        t = np.clip(((p - a) @ ab) / (ab @ ab), 0.0, 1.0)
        closest = a + t[..., None] * ab
        dk = np.linalg.norm(p - closest, axis=-1)
        closer = dk < d
        d = np.where(closer, dk, d)
        s = np.where(closer, (start[k] + t * lengths[k]) / total, s)
    return d, s


def erode(height, droplets, seed):
    """Droplet hydraulic erosion (after the well-known particle approach).

    Works on a flat Python list for speed; heights are in meters.
    """
    n = RES
    h = height.ravel().tolist()
    rnd = random.Random(seed)
    inertia, capacity_k, min_slope = 0.05, 4.0, 0.01
    erode_k, deposit_k, evaporate, gravity = 0.3, 0.3, 0.02, 4.0
    max_steps = 48
    scale = 0.04  # heights are meters; the classic parameters expect ~0..4 units

    def grad(px, pz):
        ix, iz = int(px), int(pz)
        fx, fz = px - ix, pz - iz
        k = iz * n + ix
        h00, h10, h01, h11 = h[k] * scale, h[k + 1] * scale, h[k + n] * scale, h[k + n + 1] * scale
        gx = (h10 - h00) * (1 - fz) + (h11 - h01) * fz
        gz = (h01 - h00) * (1 - fx) + (h11 - h10) * fx
        hh = h00 * (1 - fx) * (1 - fz) + h10 * fx * (1 - fz) + h01 * (1 - fx) * fz + h11 * fx * fz
        return gx, gz, hh

    for _ in range(droplets):
        px, pz = rnd.uniform(2, n - 3), rnd.uniform(2, n - 3)
        dx = dz = 0.0
        speed, water, sediment = 1.0, 1.0, 0.0
        for _step in range(max_steps):
            ix, iz = int(px), int(pz)
            fx, fz = px - ix, pz - iz
            gx, gz, h0 = grad(px, pz)
            dx = dx * inertia - gx * (1 - inertia)
            dz = dz * inertia - gz * (1 - inertia)
            ln = math.hypot(dx, dz)
            if ln < 1e-9:
                break
            dx, dz = dx / ln, dz / ln
            px += dx
            pz += dz
            if px < 1 or px >= n - 2 or pz < 1 or pz >= n - 2:
                break
            _, _, h1 = grad(px, pz)
            dh = h1 - h0
            cap = max(-dh, min_slope) * speed * water * capacity_k
            k = iz * n + ix
            w = ((1 - fx) * (1 - fz), fx * (1 - fz), (1 - fx) * fz, fx * fz)
            cells = (k, k + 1, k + n, k + n + 1)
            if sediment > cap or dh > 0:
                amount = min(dh, sediment) if dh > 0 else (sediment - cap) * deposit_k
                sediment -= amount
                for c, wt in zip(cells, w):
                    h[c] += amount * wt / scale
            else:
                amount = min((cap - sediment) * erode_k, -dh)
                for c, wt in zip(cells, w):
                    take = amount * wt
                    h[c] -= take / scale
                    sediment += take
            speed = math.sqrt(max(speed * speed + dh * gravity, 0.0))
            water *= 1 - evaporate
    return np.array(h).reshape(height.shape)


def build_heights():
    t0 = time.time()
    noise.seed_set(SEED)
    coords = np.linspace(-HALF, HALF, RES)
    xs, zs = np.meshgrid(coords, coords)

    hills = normalize(field(lambda p: noise.hybrid_multi_fractal(p, 0.9, 2.0, 6, 0.8, 1.0, noise_basis="PERLIN_NEW"), 0.0032))
    detail = normalize(field(lambda p: noise.fractal(p, 0.8, 2.1, 3, noise_basis="PERLIN_NEW"), 0.018, (40, 13)))
    ridges = normalize(field(lambda p: noise.ridged_multi_fractal(p, 0.95, 2.1, 7, 1.0, 2.2, noise_basis="PERLIN_NEW"), 0.0042, (-17, 91)))
    hetero = normalize(field(lambda p: noise.hetero_terrain(p, 0.8, 2.0, 5, 0.6, noise_basis="PERLIN_NEW"), 0.006, (55, -33)))
    coast = normalize(field(lambda p: noise.fractal(p, 0.7, 2.0, 4, noise_basis="PERLIN_NEW"), 0.0045, (-71, 29)))
    print(f"noise fields: {time.time() - t0:.1f}s")

    h = 4.0 + hills * 18.0 + detail * 1.5
    north = smoothstep(-120.0, -470.0, zs)
    h += north * (14.0 + ridges ** 1.6 * 82.0)
    se = smoothstep(120.0, 470.0, xs + zs * 0.6)
    h += se * (6.0 + hetero * 22.0)

    # The valley is an island: a rounded, ragged coastline with bays and capes, and a sea
    # that deepens towards the map edge.
    radius = (np.abs(xs) ** 4 + np.abs(zs) ** 4) ** 0.25
    coast_r = COAST_RADIUS + (coast * 2.0 - 1.0) * COAST_WOBBLE
    land = smoothstep(coast_r + 25.0, coast_r - 70.0, radius)
    sea_floor = -2.0 - 11.0 * smoothstep(coast_r, coast_r + 90.0, radius)
    h = sea_floor + (h - sea_floor) * land

    # Erode the dry landscape first, then carve the river so its channel stays clean.
    t1 = time.time()
    h = erode(h, droplets=60000, seed=SEED)
    print(f"erosion: {time.time() - t1:.1f}s")

    river = catmull_rom([(x, z) for x, z in RIVER])
    d, s = distance_to_polyline(xs, zs, river)
    # Bed falls quickly in the mountains and gently across the plain.
    mountain = BED_FOOT + (BED_SOURCE - BED_FOOT) * np.clip(1.0 - s / FOOT_AT, 0.0, 1.0) ** 1.5
    plain = BED_FOOT + (BED_MOUTH - BED_FOOT) * np.clip((s - FOOT_AT) / (1.0 - FOOT_AT), 0.0, 1.0)
    bed = np.where(s < FOOT_AT, mountain, plain)
    # Width of the valley grows downstream; near the spring it is a narrow gorge.
    valley = smoothstep(18.0 + 10.0 * s, 70.0 + 90.0 * s, d)
    floor = bed + 5.0 + np.maximum(h - bed - 5.0, 0.0) * 0.3
    carved = floor + (h - floor) * valley
    bank = smoothstep(6.0 + 4.0 * s, 18.0 + 10.0 * s, d)
    carved = bed + (carved - bed) * bank
    # Carving only ever digs: out at sea the river must not raise a spit above the water.
    h = np.minimum(h, carved)
    # Around the spring the clamped distance carves a small pond that feeds the river.
    return xs, zs, h, river


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def make_terrain_object(xs, zs, h):
    n = RES
    verts = np.stack([xs.ravel(), -zs.ravel(), h.ravel()], axis=-1).astype(np.float32)
    mesh = bpy.data.meshes.new("Terrain")
    mesh.vertices.add(n * n)
    mesh.vertices.foreach_set("co", verts.ravel())

    ii, jj = np.meshgrid(np.arange(n - 1), np.arange(n - 1))
    a = (jj * n + ii).ravel()
    quads = np.stack([a, a + 1, a + n + 1, a + n], axis=-1)
    # Blender Y is flipped relative to game Z, so reverse winding to keep normals up.
    quads = quads[:, ::-1]
    mesh.loops.add(quads.size)
    mesh.loops.foreach_set("vertex_index", quads.ravel().astype(np.int32))
    mesh.polygons.add(len(quads))
    mesh.polygons.foreach_set("loop_start", (np.arange(len(quads)) * 4).astype(np.int32))
    mesh.update(calc_edges=True)
    mesh.validate()

    obj = bpy.data.objects.new("Terrain", mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.data.materials.append(terrain_material())
    return obj


def terrain_material():
    """Height and slope colored material, close to the in-game look, for previews."""
    mat = bpy.data.materials.new("TerrainPreview")
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.95
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    mapr = nt.nodes.new("ShaderNodeMapRange")
    mapr.inputs["From Min"].default_value = -3.0
    mapr.inputs["From Max"].default_value = 90.0
    nt.links.new(geo.outputs["Position"], sep.inputs["Vector"])
    nt.links.new(sep.outputs["Z"], mapr.inputs["Value"])
    nt.links.new(mapr.outputs["Result"], ramp.inputs["Fac"])
    els = ramp.color_ramp.elements
    stops = [
        (0.0, (0.45, 0.42, 0.30)), (0.04, (0.80, 0.72, 0.50)), (0.06, (0.36, 0.56, 0.22)),
        (0.30, (0.24, 0.42, 0.17)), (0.50, (0.42, 0.40, 0.36)), (0.80, (0.55, 0.54, 0.52)),
        (0.90, (0.95, 0.96, 0.98)),
    ]
    els[0].position, els[0].color = stops[0][0], (*stops[0][1], 1)
    els[1].position, els[1].color = stops[1][0], (*stops[1][1], 1)
    for pos, col in stops[2:]:
        e = els.new(pos)
        e.color = (*col, 1)
    # Steep faces read as rock.
    dot = nt.nodes.new("ShaderNodeVectorMath")
    dot.operation = "DOT_PRODUCT"
    dot.inputs[1].default_value = (0, 0, 1)
    nt.links.new(geo.outputs["Normal"], dot.inputs[0])
    steep = nt.nodes.new("ShaderNodeMapRange")
    steep.inputs["From Min"].default_value = 0.82
    steep.inputs["From Max"].default_value = 0.68
    nt.links.new(dot.outputs["Value"], steep.inputs["Value"])
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.inputs["B"].default_value = (0.45, 0.43, 0.40, 1)
    nt.links.new(steep.outputs["Result"], mix.inputs["Factor"])
    nt.links.new(ramp.outputs["Color"], mix.inputs["A"])
    nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_river_curve(river):
    curve = bpy.data.curves.new("River", "CURVE")
    curve.dimensions = "3D"
    spline = curve.splines.new("POLY")
    spline.points.add(len(river) - 1)
    for p, (x, z) in zip(spline.points, river):
        p.co = (x, -z, 0.3, 1.0)
    obj = bpy.data.objects.new("River", curve)
    obj.hide_render = True
    bpy.context.scene.collection.objects.link(obj)


def make_water():
    bpy.ops.mesh.primitive_plane_add(size=SIZE * 1.6, location=(0, 0, 0))
    water = bpy.context.active_object
    water.name = "Water"
    mat = bpy.data.materials.new("Water")
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.10, 0.30, 0.42, 1)
    bsdf.inputs["Roughness"].default_value = 0.08
    water.data.materials.append(mat)


def main():
    t0 = time.time()
    xs, zs, h, river = build_heights()
    clear_scene()
    make_terrain_object(xs, zs, h)
    make_river_curve(river)
    make_water()
    os.makedirs(os.path.dirname(OUT_BLEND), exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=OUT_BLEND, compress=True)
    print(f"saved {OUT_BLEND}: min {h.min():.1f} m, max {h.max():.1f} m, {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
