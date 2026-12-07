"""Low-poly vegetation and rocks for Dolina.

Run headless (does not touch any open scene):
    blender -b --factory-startup -P tools/blender/trees_generate.py

Produces:
    art/trees.blend             editable source (one object per asset, origin at the base)
    assets/models/trees.glb     what the game loads; meshes are looked up by name
    docs/trees_blender.png      preview render (skip with `-- --no-render`)

Every asset uses a single material and per-face vertex colors, so each exports as one
glTF primitive and the game can draw thousands of them with one shared material.
Sizes are in meters; the game adds random scale and rotation per instance.
"""

import math
import os
import random
import sys

import bmesh
import bpy
from mathutils import Matrix, Vector

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT_BLEND = os.path.join(ROOT, "art", "trees.blend")
OUT_GLB = os.path.join(ROOT, "assets", "models", "trees.glb")
OUT_PNG = os.path.join(ROOT, "docs", "trees_blender.png")

BARK = (0.33, 0.22, 0.14)
PINE_BARK = (0.55, 0.30, 0.17)
BIRCH_BARK = (0.88, 0.87, 0.82)
SPRUCE = (0.13, 0.30, 0.20)
PINE = (0.20, 0.38, 0.18)
OAK = (0.27, 0.47, 0.17)
BIRCH = (0.50, 0.64, 0.22)
BUSH = (0.30, 0.50, 0.20)
ROCK = (0.47, 0.46, 0.43)


def jitter(color, rng, amount=0.06):
    k = 1.0 + rng.uniform(-amount, amount)
    return tuple(min(1.0, max(0.0, c * k + rng.uniform(-0.015, 0.015))) for c in color)


class Builder:
    """Collects parts into one bmesh, remembering a base color per face."""

    def __init__(self, seed):
        self.bm = bmesh.new()
        self.rng = random.Random(seed)
        self.face_color = {}

    def _tag(self, faces, color, amount=0.06):
        for f in faces:
            self.face_color[f] = jitter(color, self.rng, amount)

    def _new_faces(self, before):
        return [f for f in self.bm.faces if f not in before]

    def cylinder(self, z0, z1, r0, r1, color, segments=6, lean=(0.0, 0.0)):
        before = set(self.bm.faces)
        ret = bmesh.ops.create_cone(
            self.bm, cap_ends=True, cap_tris=False, segments=segments,
            radius1=r0, radius2=r1, depth=z1 - z0,
        )
        m = Matrix.Translation((lean[0] * 0.5, lean[1] * 0.5, (z0 + z1) / 2))
        shear = Matrix.Identity(4)
        shear[0][2] = lean[0] / (z1 - z0)
        shear[1][2] = lean[1] / (z1 - z0)
        bmesh.ops.transform(self.bm, matrix=m @ shear, verts=ret["verts"])
        self._tag(self._new_faces(before), color, 0.04)

    def cone(self, z0, z1, radius, color, segments=7, wobble=0.15):
        before = set(self.bm.faces)
        ret = bmesh.ops.create_cone(
            self.bm, cap_ends=True, cap_tris=True, segments=segments,
            radius1=radius, radius2=0.0, depth=z1 - z0,
        )
        rot = Matrix.Rotation(self.rng.uniform(0, math.tau), 4, "Z")
        bmesh.ops.transform(self.bm, matrix=Matrix.Translation((0, 0, (z0 + z1) / 2)) @ rot, verts=ret["verts"])
        for v in ret["verts"]:
            if v.co.z < (z0 + z1) / 2:  # ragged lower rim
                v.co.x *= 1.0 + self.rng.uniform(-wobble, wobble)
                v.co.y *= 1.0 + self.rng.uniform(-wobble, wobble)
                v.co.z += self.rng.uniform(-wobble, wobble) * radius * 0.4
        self._tag(self._new_faces(before), color)

    def blob(self, center, size, color, subdiv=1, roughness=0.18, amount=0.08):
        before = set(self.bm.faces)
        ret = bmesh.ops.create_icosphere(self.bm, subdivisions=subdiv, radius=1.0)
        for v in ret["verts"]:
            v.co *= 1.0 + self.rng.uniform(-roughness, roughness)
            v.co.x *= size[0]
            v.co.y *= size[1]
            v.co.z *= size[2]
            v.co += Vector(center)
        self._tag(self._new_faces(before), color, amount)

    def finish(self, name):
        bm = self.bm
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        mesh = bpy.data.meshes.new(name)
        layer = bm.loops.layers.color.new("Col")
        for f in bm.faces:
            c = self.face_color.get(f, (1, 0, 1))
            f.smooth = False
            # Simple baked light: faces turned to the sky are lighter, undersides darker.
            shade = 0.82 + 0.18 * max(-1.0, min(1.0, f.normal.z))
            for loop in f.loops:
                loop[layer] = (c[0] * shade, c[1] * shade, c[2] * shade, 1.0)
        bm.to_mesh(mesh)
        bm.free()
        mesh.color_attributes.active_color = mesh.color_attributes["Col"]
        # The glTF exporter writes the render color as COLOR_0; without it COLOR_0 is white.
        mesh.color_attributes.render_color_index = mesh.color_attributes.active_color_index
        obj = bpy.data.objects.new(name, mesh)
        return obj


def spruce(name, seed, height=10.0):
    b = Builder(seed)
    b.cylinder(-0.3, 1.6, 0.30, 0.22, BARK)
    tiers = 4
    for t in range(tiers):
        k = t / tiers
        z0 = 1.0 + k * (height - 2.2)
        z1 = z0 + (height - 1.0) * (0.42 - k * 0.06)
        z1 = min(z1, height)
        b.cone(z0, z1, 3.1 * (1.0 - k * 0.68), jitter(SPRUCE, b.rng, 0.08), segments=8)
    return b.finish(name)


def pine(name, seed, height=12.0):
    b = Builder(seed)
    lean = (b.rng.uniform(-0.4, 0.4), b.rng.uniform(-0.4, 0.4))
    trunk_top = height * 0.8
    b.cylinder(-0.3, trunk_top, 0.34, 0.18, PINE_BARK, lean=lean)
    top = Vector((lean[0], lean[1], trunk_top))
    for i in range(4):
        a = i / 4 * math.tau + b.rng.uniform(-0.5, 0.5)
        off = Vector((math.cos(a), math.sin(a), 0.0)) * b.rng.uniform(0.5, 1.1)
        z = top.z - 1.0 + i * 0.55 + b.rng.uniform(-0.2, 0.3)
        size = (b.rng.uniform(1.4, 1.9), b.rng.uniform(1.4, 1.9), b.rng.uniform(0.9, 1.2))
        b.blob((top.x + off.x, top.y + off.y, z), size, jitter(PINE, b.rng, 0.08))
    # A small branch stub to break the silhouette.
    b.cylinder(height * 0.5, height * 0.62, 0.09, 0.05, PINE_BARK, segments=4, lean=(1.2, 0.3))
    return b.finish(name)


def oak(name, seed, height=9.0):
    b = Builder(seed)
    b.cylinder(-0.3, height * 0.42, 0.55, 0.4, BARK, segments=7)
    b.cylinder(height * 0.3, height * 0.6, 0.25, 0.15, BARK, segments=5, lean=(1.4, 0.4))
    b.cylinder(height * 0.3, height * 0.58, 0.22, 0.14, BARK, segments=5, lean=(-1.2, -0.8))
    crown = height * 0.66
    b.blob((0.0, 0.0, crown), (3.1, 3.1, 2.4), OAK, roughness=0.15)
    for i in range(5):
        a = i / 5 * math.tau + b.rng.uniform(-0.3, 0.3)
        r = b.rng.uniform(1.7, 2.4)
        size = b.rng.uniform(1.5, 2.0)
        z = crown + b.rng.uniform(-0.8, 1.2)
        b.blob((math.cos(a) * r, math.sin(a) * r, z), (size, size, size * 0.85), jitter(OAK, b.rng, 0.1))
    return b.finish(name)


def birch(name, seed, height=10.5):
    b = Builder(seed)
    # White trunk built from short sections so some can be dark-banded.
    sections = 5
    top = height * 0.8
    for i in range(sections):
        z0 = -0.3 + (top + 0.3) * i / sections
        z1 = -0.3 + (top + 0.3) * (i + 1) / sections
        r0 = 0.24 - 0.13 * i / sections
        r1 = 0.24 - 0.13 * (i + 1) / sections
        color = (0.16, 0.15, 0.14) if b.rng.random() < 0.3 else BIRCH_BARK
        b.cylinder(z0, z1, r0, r1, color, segments=5)
    for i in range(4):
        z = height * (0.45 + 0.13 * i)
        a = b.rng.uniform(0, math.tau)
        off = (math.cos(a) * 0.7, math.sin(a) * 0.7)
        w = 1.9 - i * 0.25
        b.blob((off[0], off[1], z), (w, w, 1.5), jitter(BIRCH, b.rng, 0.1))
    return b.finish(name)


def bush(name, seed):
    b = Builder(seed)
    for i in range(3):
        a = i / 3 * math.tau + b.rng.uniform(-0.4, 0.4)
        b.blob((math.cos(a) * 0.55, math.sin(a) * 0.55, 0.55), (0.9, 0.9, 0.75), jitter(BUSH, b.rng, 0.1))
    return b.finish(name)


def rock(name, seed, size=(1.6, 1.2, 0.9)):
    b = Builder(seed)
    b.blob((0.0, 0.0, size[2] * 0.45), size, ROCK, subdiv=1, roughness=0.28, amount=0.1)
    return b.finish(name)


ASSETS = [
    lambda: spruce("Spruce_A", 1),
    lambda: spruce("Spruce_B", 2, height=8.0),
    lambda: pine("Pine_A", 3),
    lambda: pine("Pine_B", 4, height=10.0),
    lambda: oak("Oak_A", 5),
    lambda: oak("Oak_B", 6, height=7.5),
    lambda: birch("Birch_A", 7),
    lambda: bush("Bush_A", 8),
    lambda: rock("Rock_A", 9),
    lambda: rock("Rock_B", 10, size=(2.4, 1.8, 1.3)),
]


def make_material():
    mat = bpy.data.materials.new("Vegetation")
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    attr = nt.nodes.new("ShaderNodeVertexColor")
    attr.layer_name = "Col"
    nt.links.new(attr.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.9
    return mat


def main():
    no_render = "--no-render" in sys.argv
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    col = bpy.data.collections.new("Vegetation")
    scene.collection.children.link(col)
    mat = make_material()
    objs = []
    for i, make in enumerate(ASSETS):
        obj = make()
        obj.data.materials.append(mat)
        obj.location = ((i % 5) * 9.0 - 18.0, (i // 5) * -10.0, 0.0)  # tidy preview layout
        col.objects.link(obj)
        objs.append(obj)
        print(f"{obj.name}: {len(obj.data.polygons)} faces")

    os.makedirs(os.path.dirname(OUT_BLEND), exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=OUT_BLEND, compress=True)

    # Export with every asset at the origin, so the game places them by their base.
    for o in objs:
        o.location = (0.0, 0.0, 0.0)
        o.select_set(True)
    os.makedirs(os.path.dirname(OUT_GLB), exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=OUT_GLB,
        export_format="GLB",
        use_selection=True,
        export_vertex_color="NAME",
        export_vertex_color_name="Col",
        export_all_vertex_colors=False,
        export_normals=True,
        export_texcoords=False,
        export_yup=True,
    )
    print(f"exported {OUT_GLB}")

    if no_render:
        return
    for i, o in enumerate(objs):
        o.location = ((i % 5) * 9.0 - 18.0, (i // 5) * -10.0, 0.0)
    bpy.ops.mesh.primitive_plane_add(size=80, location=(0, -5, 0))
    ground = bpy.context.active_object
    gmat = bpy.data.materials.new("Ground")
    gmat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.25, 0.42, 0.16, 1)
    ground.data.materials.append(gmat)
    cam_data = bpy.data.cameras.new("Cam")
    cam = bpy.data.objects.new("Cam", cam_data)
    scene.collection.objects.link(cam)
    cam.location = (0.0, 42.0, 17.0)
    cam.rotation_euler = (Vector((0, -5, 4.5)) - cam.location).to_track_quat("-Z", "Y").to_euler()
    cam_data.lens = 35
    scene.camera = cam
    sun = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN"))
    sun.data.energy = 4.0
    sun.rotation_euler = (math.radians(50), 0, math.radians(150))
    scene.collection.objects.link(sun)
    world = bpy.data.worlds.new("Sky")
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.55, 0.7, 0.9, 1)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.8
    scene.world = world
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = 1600
    scene.render.resolution_y = 700
    scene.render.filepath = OUT_PNG
    bpy.ops.render.render(write_still=True)


main()
