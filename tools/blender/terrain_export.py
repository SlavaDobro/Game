"""Bakes art/terrain.blend into the game's terrain files.

Run after generating or sculpting the terrain:
    blender -b art/terrain.blend -P tools/blender/terrain_export.py

Writes:
    assets/terrain/height.bin   ground heights on the game grid (257 x 257, 4 m)
    assets/terrain/water.bin    initial water depth (lake + river), the game simulation takes over
    assets/terrain/springs.txt  water sources: "x z flow_m3_per_s", one per line
    docs/terrain_blender.png    preview render (skipped with --no-render)

Heights are taken by casting rays at the evaluated "Terrain" object, so sculpting, modifiers or
even a remeshed terrain all work. The spring is the first point of the "River" curve.

File format (.bin): 4-byte magic, u32 side, f32 cell size, then side*side f32 little-endian,
row by row from game z = -512 to +512, each row from x = -512 to +512.
"""

import math
import os
import struct
import sys

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT_DIR = os.path.join(ROOT, "assets", "terrain")
GRID = 256
CELL = 4.0
HALF = GRID * CELL / 2
SPRING_FLOW = 40.0  # m^3/s
RIVER_DEPTH = 1.2  # initial depth along the river, meters


def sample_heights(obj):
    depsgraph = bpy.context.evaluated_depsgraph_get()
    bvh = BVHTree.FromObject(obj, depsgraph)
    side = GRID + 1
    heights = np.zeros((side, side), dtype=np.float32)
    misses = 0
    for j in range(side):
        # Nudge the outermost samples inwards so rays don't miss along the mesh border.
        z = min(max(j * CELL - HALF, -HALF + 0.01), HALF - 0.01)
        for i in range(side):
            x = min(max(i * CELL - HALF, -HALF + 0.01), HALF - 0.01)
            # Game z maps to Blender -y.
            hit = bvh.ray_cast(Vector((x, -z, 1000.0)), Vector((0, 0, -1)))
            if hit[0] is None:
                misses += 1
                heights[j, i] = -13.0
            else:
                heights[j, i] = hit[0].z
    if misses:
        print(f"warning: {misses} samples missed the terrain, set to -13 m")
    return heights


def river_points():
    river = bpy.data.objects.get("River")
    if river is None:
        return []
    mw = river.matrix_world
    pts = []
    for spline in river.data.splines:
        src = spline.points if spline.type in {"POLY", "NURBS"} else spline.bezier_points
        for p in src:
            co = mw @ Vector(p.co[:3])
            pts.append((co.x, -co.y))  # game x, z
    return pts


def initial_water(heights, river):
    side = GRID + 1
    coords = np.arange(side) * CELL - HALF
    xs, zs = np.meshgrid(coords, coords)
    # Lake: everything below the water level fills up to it.
    depth = np.maximum(0.0, -heights)
    if len(river) >= 2:
        poly = np.array(river)
        # Densify so every grid point finds a close sample.
        dense = []
        for a, b in zip(poly[:-1], poly[1:]):
            n = max(2, int(np.linalg.norm(b - a) / 2.0))
            for t in np.linspace(0.0, 1.0, n, endpoint=False):
                dense.append(a + (b - a) * t)
        dense.append(poly[-1])
        dense = np.array(dense)
        surface = np.full(xs.shape, -np.inf)
        for px, pz in dense:
            gi = int(round((px + HALF) / CELL))
            gj = int(round((pz + HALF) / CELL))
            if not (0 <= gi < side and 0 <= gj < side):
                continue
            # Water surface here: the local channel bottom plus the river depth.
            r = 4
            j0, j1 = max(0, gj - r), min(side, gj + r + 1)
            i0, i1 = max(0, gi - r), min(side, gi + r + 1)
            bottom = heights[j0:j1, i0:i1].min()
            dist = np.hypot(xs[j0:j1, i0:i1] - px, zs[j0:j1, i0:i1] - pz)
            level = np.where(dist < 14.0, bottom + RIVER_DEPTH, -np.inf)
            surface[j0:j1, i0:i1] = np.maximum(surface[j0:j1, i0:i1], level)
        depth = np.maximum(depth, np.maximum(0.0, surface - heights))
    return depth.astype(np.float32)


def write_grid(path, magic, data):
    side = data.shape[0]
    with open(path, "wb") as f:
        f.write(magic)
        f.write(struct.pack("<If", side, CELL))
        f.write(data.astype("<f4").tobytes())


def render_preview(path):
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = 1600
    scene.render.resolution_y = 900
    scene.render.filepath = path
    world = bpy.data.worlds.new("Sky") if scene.world is None else scene.world
    scene.world = world
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.55, 0.70, 0.88, 1)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.8

    sun_data = bpy.data.lights.new("Sun", "SUN")
    sun_data.energy = 3.5
    sun = bpy.data.objects.new("Sun", sun_data)
    sun.rotation_euler = (math.radians(50), 0, math.radians(35))
    scene.collection.objects.link(sun)

    cam_data = bpy.data.cameras.new("Cam")
    cam_data.lens = 30
    cam_data.clip_end = 5000
    cam = bpy.data.objects.new("Cam", cam_data)
    cam.location = (650, -900, 620)
    direction = Vector((0, -60, 0)) - cam.location
    cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(cam)
    scene.camera = cam
    bpy.ops.render.render(write_still=True)


def main():
    terrain = bpy.data.objects.get("Terrain")
    if terrain is None:
        sys.exit("No object named 'Terrain' in this file")
    os.makedirs(OUT_DIR, exist_ok=True)

    heights = sample_heights(terrain)
    write_grid(os.path.join(OUT_DIR, "height.bin"), b"DLHM", heights)

    river = river_points()
    water = initial_water(heights, river)
    write_grid(os.path.join(OUT_DIR, "water.bin"), b"DLWD", water)

    with open(os.path.join(OUT_DIR, "springs.txt"), "w", encoding="utf-8") as f:
        f.write("# x z flow_m3_per_s (game coordinates)\n")
        if river:
            x, z = river[0]
            f.write(f"{x:.1f} {z:.1f} {SPRING_FLOW:.1f}\n")

    print(f"heights {heights.min():.1f}..{heights.max():.1f} m, "
          f"wet cells {(water > 0.05).sum()}, spring {river[0] if river else None}")

    if "--no-render" not in sys.argv:
        render_preview(os.path.join(ROOT, "docs", "terrain_blender.png"))


if __name__ == "__main__":
    main()
