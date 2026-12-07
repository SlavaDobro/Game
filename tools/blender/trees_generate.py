"""Realistic game trees for Dolina, built from Poly Haven (CC0) bark and twig/leaf textures.

Run headless (does not touch any open scene):
    blender -b --factory-startup -P tools/blender/trees_generate.py

Pipeline, the way games usually do foliage:
  1. Cut individual twigs and leaves out of the Poly Haven atlases (by their alpha masks).
  2. Assemble them into a few "branch cards" (a spruce bough, a pine tuft, a leaf clump) and
     bake each to an RGBA texture with an orthographic render.
  3. Build each tree from a textured trunk, a few branches and 40-110 of those cards.
     Card normals point away from the crown so the foliage is lit as one soft volume.

Produces:
    assets/textures/trees/cards/<card>.png   baked branch cards (colour + alpha)
    assets/models/trees.glb                  meshes <Tree>_Bark and <Tree>_Leaves, plus rocks;
                                             the game assigns materials by name
    art/trees.blend                          the generated scene, for inspection
    docs/trees_blender.png                   preview (skip with `-- --no-render`)
"""

import math
import os
import random
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TEX = os.path.join(ROOT, "assets", "textures", "trees")
CARDS = os.path.join(TEX, "cards")
OUT_GLB = os.path.join(ROOT, "assets", "models", "trees.glb")
OUT_BLEND = os.path.join(ROOT, "art", "trees.blend")
OUT_PNG = os.path.join(ROOT, "docs", "trees_blender.png")


# --------------------------------------------------------------------------------------------
# 1. Sprites from the atlases
# --------------------------------------------------------------------------------------------

def load_rgba(path):
    img = bpy.data.images.load(path, check_existing=True)
    w, h = img.size
    px = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(px)
    return px.reshape(h, w, 4)  # rows bottom-up, like Blender UVs


def _shift(a, dy, dx, fill):
    """a shifted by (dy, dx) cells, edges filled with `fill`."""
    out = np.full_like(a, fill)
    h, w = a.shape
    out[max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)] =         a[max(-dy, 0):h + min(-dy, 0), max(-dx, 0):w + min(-dx, 0)]
    return out


NEIGHBOURS = ((1, 0), (-1, 0), (0, 1), (0, -1))


def find_sprites(set_name, part, min_cells=30, max_cells=4000, erode=0, green=0.92):
    """Bounding boxes (u0, v0, u1, v1) of green, opaque islands in an atlas.

    Also writes a cleaned alpha mask image `Mask_<set>` that keeps only the chosen islands:
    a sprite's box often overlaps neighbouring junk (stretched bark, stems), which the
    original alpha would let through.

    `erode` (cells) cuts thin stems before labelling, so leaves joined by twigs come out as
    separate sprites; each island then grows back by the same amount inside the alpha.
    `min_cells` counts cells after erosion.
    """
    alpha = load_rgba(os.path.join(TEX, set_name, f"{part}_alpha.jpg"))
    diff = load_rgba(os.path.join(TEX, set_name, f"{part}_diff.jpg"))
    step = 8
    full_mask = alpha[::step, ::step, 0] > 0.5
    mask = full_mask.copy()
    for _ in range(erode):
        for dy, dx in NEIGHBOURS:
            mask &= _shift(mask, dy, dx, False)
    col = diff[::step, ::step, :3]
    h, w = mask.shape
    labels = np.zeros((h, w), dtype=np.int32)
    boxes = []
    keep = []
    sizes = []
    current = 0
    for y0 in range(h):
        for x0 in range(w):
            if not mask[y0, x0] or labels[y0, x0]:
                continue
            current += 1
            stack = [(y0, x0)]
            labels[y0, x0] = current
            cells = []
            while stack:
                y, x = stack.pop()
                cells.append((y, x))
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not labels[ny, nx]:
                        labels[ny, nx] = current
                        stack.append((ny, nx))
            if min_cells <= len(cells) <= max_cells:
                sizes.append(current)

    # Grow the eroded islands back (each free alpha cell takes a neighbour's label).
    for _ in range(erode):
        for dy, dx in NEIGHBOURS:
            src = _shift(labels, dy, dx, 0)
            take = full_mask & (labels == 0) & (src > 0)
            labels[take] = src[take]

    for current in sizes:
        ys, xs = np.nonzero(labels == current)
        rgb = col[ys, xs].mean(axis=0)
        # Foliage only: greenish islands. Bark strips, cones and bare stems are brown.
        if not (rgb[1] > rgb[0] * green and rgb[1] > rgb[2] * 1.15):
            continue
        bw, bh = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
        # Thin sticks (single stems, stretched texture bleed) are not foliage.
        if max(bw, bh) / min(bw, bh) > 3.5:
            continue
        keep.append(current)
        boxes.append((xs.min() / w, ys.min() / h, (xs.max() + 1) / w, (ys.max() + 1) / h))
    print(f"{set_name}/{part}: {len(boxes)} sprites")
    if not boxes:
        raise SystemExit(f"no foliage sprites found in {set_name}/{part}")

    # Cleaned mask: chosen islands only (grown by one cell so edges aren't clipped),
    # intersected with the full-resolution alpha.
    chosen = np.isin(labels, keep)
    grown = chosen.copy()
    for dy, dx in NEIGHBOURS:
        grown |= _shift(chosen, dy, dx, False)
    full = np.repeat(np.repeat(grown, step, axis=0), step, axis=1)
    H, W = alpha.shape[:2]
    full = full[:H, :W]
    a = np.where(full, alpha[:, :, 0], 0.0).astype(np.float32)
    img = bpy.data.images.new(f"Mask_{set_name}", W, H, alpha=False, float_buffer=True)
    img.colorspace_settings.name = "Non-Color"
    rgba = np.stack([a, a, a, np.ones_like(a)], axis=-1).ravel()
    img.pixels.foreach_set(rgba)
    img.pack()
    return boxes


# --------------------------------------------------------------------------------------------
# 2. Branch cards
# --------------------------------------------------------------------------------------------

def sprite_material(set_name, part):
    """Flat, unlit sprite material: emission = albedo, so the bake stores plain colour."""
    mat = bpy.data.materials.new(f"Sprite_{set_name}")
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(os.path.join(TEX, set_name, f"{part}_diff.jpg"), check_existing=True)
    atex = nt.nodes.new("ShaderNodeTexImage")
    atex.image = bpy.data.images[f"Mask_{set_name}"]  # made by find_sprites
    shade = nt.nodes.new("ShaderNodeVertexColor")
    shade.layer_name = "Shade"
    mul = nt.nodes.new("ShaderNodeMix")
    mul.data_type = "RGBA"
    mul.blend_type = "MULTIPLY"
    mul.inputs["Factor"].default_value = 1.0
    nt.links.new(tex.outputs["Color"], mul.inputs[6])
    nt.links.new(shade.outputs["Color"], mul.inputs[7])
    emit = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(mul.outputs[2], emit.inputs["Color"])
    clip = nt.nodes.new("ShaderNodeMath")
    clip.operation = "GREATER_THAN"
    clip.inputs[1].default_value = 0.5
    nt.links.new(atex.outputs["Color"], clip.inputs[0])
    transparent = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(clip.outputs[0], mix.inputs["Fac"])
    nt.links.new(transparent.outputs[0], mix.inputs[1])
    nt.links.new(emit.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    return mat


def add_sprite(bm, uv_layer, shade_layer, box, center, up, height, depth, shade):
    """A quad showing one atlas sprite; its +v axis points along `up` (in the XY plane)."""
    u0, v0, u1, v1 = box
    aspect = (u1 - u0) / max(v1 - v0, 1e-6)
    width = height * aspect
    up = Vector((up.x, up.y, 0.0)).normalized()
    side = Vector((up.y, -up.x, 0.0))
    c = Vector((center.x, center.y, depth))
    corners = [
        (c - side * width / 2, (u0, v0)),
        (c + side * width / 2, (u1, v0)),
        (c + side * width / 2 + up * height, (u1, v1)),
        (c - side * width / 2 + up * height, (u0, v1)),
    ]
    verts = [bm.verts.new(p) for p, _ in corners]
    face = bm.faces.new(verts)
    for loop, (_, uv) in zip(face.loops, corners):
        loop[uv_layer].uv = uv
        loop[shade_layer] = (shade, shade, shade, 1.0)


def bake_card(name, set_name, part, layout, size, px, seed, **sprite_filter):
    """Lays sprites out with `layout(add, rng)`, renders them top-down to cards/<name>.png.

    The card spans x in [-size.x/2, size.x/2] and y in [0, size.y]; its base is at y = 0.
    """
    rng = random.Random(seed)
    boxes = find_sprites(set_name, part, **sprite_filter)
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    shade_layer = bm.loops.layers.color.new("Shade")

    def add(center, direction, height, depth):
        box = rng.choice(boxes)
        # Twigs lower in the stack sit in the shade of those above.
        shade = 0.55 + 0.45 * depth * rng.uniform(0.85, 1.0)
        add_sprite(bm, uv_layer, shade_layer, box, center, direction, height, depth, shade)

    layout(add, rng)
    mesh = bpy.data.meshes.new(f"Card_{name}")
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(sprite_material(set_name, part))
    obj = bpy.data.objects.new(f"Card_{name}", mesh)

    scene = bpy.data.scenes.new(f"Bake_{name}")
    scene.collection.objects.link(obj)
    cam_data = bpy.data.cameras.new(f"BakeCam_{name}")
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = max(size)
    cam = bpy.data.objects.new(f"BakeCam_{name}", cam_data)
    cam.location = (0.0, size[1] / 2, 10.0)
    scene.collection.objects.link(cam)
    scene.camera = cam
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.film_transparent = True
    scene.render.resolution_x = px[0]
    scene.render.resolution_y = px[1]
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.eevee.taa_render_samples = 32
    os.makedirs(CARDS, exist_ok=True)
    scene.render.filepath = os.path.join(CARDS, f"{name}.png")
    bpy.ops.render.render(write_still=True, scene=scene.name)
    print(f"card {name}: {len(mesh.polygons)} sprites baked")
    # The exporter writes every scene; empty ones (no `nodes`) break Bevy's glTF loader.
    bpy.data.scenes.remove(scene)
    bpy.data.objects.remove(obj)
    bpy.data.objects.remove(cam)


def spruce_bough(add, rng):
    """A drooping spruce bough, 2 m long, growing along +Y from the origin."""
    length = 2.0
    n = 70
    for k in range(n):
        t = k / n
        y = t * length
        for s in (-1, 1):
            angle = math.radians(rng.uniform(35, 65)) * s
            d = Vector((math.sin(angle), math.cos(angle), 0))
            h = (0.55 - 0.3 * t) * rng.uniform(0.8, 1.15)
            add(Vector((rng.uniform(-0.03, 0.03), y, 0)), d, h, rng.uniform(0.2, 1.0))
    for _ in range(6):
        a = rng.uniform(-0.4, 0.4)
        add(Vector((0, length * 0.92, 0)), Vector((math.sin(a), math.cos(a), 0)), 0.3,
            rng.uniform(0.9, 0.99))


def pine_tuft(add, rng):
    """A pine branch end: needle fascicles radiating from a short stem."""
    for _ in range(46):
        a = max(-1.0, min(1.0, rng.gauss(0, 0.5)))
        d = Vector((math.sin(a), math.cos(a), 0))
        base = Vector((rng.uniform(-0.1, 0.1), rng.uniform(0.05, 0.45), 0))
        add(base, d, rng.uniform(0.5, 0.75), rng.uniform(0.2, 1.0))


def leaf_clump(add, rng):
    """A round clump of leaves, about 1.5 m across."""
    for _ in range(260):
        r = 0.5 * math.sqrt(rng.random())
        a = rng.uniform(0, math.tau)
        p = Vector((math.cos(a) * r, 0.8 + math.sin(a) * r, 0))
        b = rng.uniform(0, math.tau)
        d = Vector((math.cos(b), math.sin(b), 0))
        # Leaves near the centre are on top of the clump.
        depth = 1.0 - r / 0.5 * rng.uniform(0.4, 0.9)
        add(p - d * 0.08, d, rng.uniform(0.2, 0.3), depth)


# --------------------------------------------------------------------------------------------
# 3. Trees
# --------------------------------------------------------------------------------------------

class Tree:
    """Collects bark and leaf geometry; leaf normals point away from the crown."""

    def __init__(self, name, seed):
        self.name = name
        self.rng = random.Random(seed)
        self.bark = bmesh.new()
        self.bark_uv = self.bark.loops.layers.uv.new("UVMap")
        self.leaves = bmesh.new()
        self.leaves_uv = self.leaves.loops.layers.uv.new("UVMap")
        self.leaf_normals = []  # one per leaf vertex, in creation order

    def limb(self, base, tip, r0, r1, sides=8, tile=1.2):
        """Tapered cylinder from base to tip with a bark UV wrap (tile = metres per repeat)."""
        base, tip = Vector(base), Vector(tip)
        axis = tip - base
        length = axis.length
        z = axis.normalized()
        x = z.orthogonal().normalized()
        y = z.cross(x)
        rings = max(2, int(length / 0.8) + 1)
        grid = []
        for i in range(rings):
            t = i / (rings - 1)
            r = r0 + (r1 - r0) * t
            ring = []
            for k in range(sides + 1):
                a = k / sides * math.tau
                p = base + axis * t + (x * math.cos(a) + y * math.sin(a)) * r
                ring.append(self.bark.verts.new(p))
            grid.append(ring)
        circumference = math.tau * max(r0, 0.05)
        for i in range(rings - 1):
            for k in range(sides):
                f = self.bark.faces.new((grid[i][k], grid[i][k + 1], grid[i + 1][k + 1], grid[i + 1][k]))
                f.smooth = True
                for loop, (ii, kk) in zip(f.loops, ((i, k), (i, k + 1), (i + 1, k + 1), (i + 1, k))):
                    u = kk / sides * circumference / tile
                    v = ii / (rings - 1) * length / tile
                    loop[self.bark_uv].uv = (u, v)

    def card(self, base, direction, side, length, width, crown):
        """A branch card: its v axis runs from `base` along `direction`, u along `side`."""
        base, direction, side = Vector(base), Vector(direction).normalized(), Vector(side).normalized()
        corners = [
            (base - side * width / 2, (0.0, 0.0)),
            (base + side * width / 2, (1.0, 0.0)),
            (base + side * width / 2 + direction * length, (1.0, 1.0)),
            (base - side * width / 2 + direction * length, (0.0, 1.0)),
        ]
        verts = [self.leaves.verts.new(p) for p, _ in corners]
        f = self.leaves.faces.new(verts)
        f.smooth = True
        for loop, (_, uv) in zip(f.loops, corners):
            loop[self.leaves_uv].uv = uv
        for p, _ in corners:
            out = p - Vector(crown)
            # Mostly "away from the crown", tipped up: the canopy reads as one lit volume.
            n = (out.normalized() if out.length > 1e-4 else Vector((0, 0, 1))) * 0.75 + Vector((0, 0, 0.45))
            self.leaf_normals.append(n.normalized())

    def finish(self, collection):
        objs = []
        for part, bm in (("Bark", self.bark), ("Leaves", self.leaves)):
            if not bm.faces:
                bm.free()
                continue
            mesh = bpy.data.meshes.new(f"{self.name}_{part}")
            bm.to_mesh(mesh)
            bm.free()
            if part == "Leaves":
                mesh.normals_split_custom_set_from_vertices([tuple(n) for n in self.leaf_normals])
            obj = bpy.data.objects.new(f"{self.name}_{part}", mesh)
            collection.objects.link(obj)
            objs.append(obj)
        return objs


def spruce(name, seed, height):
    t = Tree(name, seed)
    rng = t.rng
    t.limb((0, 0, -0.4), (0, 0, height * 0.95), 0.32 * height / 10, 0.04)
    z = 1.0
    while z < height - 0.6:
        k = (z - 1.0) / (height - 1.6)
        reach = (3.2 * (1.0 - k) ** 0.95 + 0.35) * height / 10
        for i in range(6):
            a = i / 6 * math.tau + rng.uniform(-0.35, 0.35) + z * 1.7
            out = Vector((math.cos(a), math.sin(a), 0))
            droop = math.radians(rng.uniform(8, 25) + 15 * (1 - k))
            direction = out * math.cos(droop) - Vector((0, 0, math.sin(droop)))
            side = Vector((-out.y, out.x, 0)).normalized()
            roll = rng.uniform(-0.35, 0.35)
            side = (side * math.cos(roll) + Vector((0, 0, 1)) * math.sin(roll)).normalized()
            length = reach * rng.uniform(0.85, 1.1)
            t.card((0, 0, z), direction, side, length, length * 0.8, (0, 0, z + 0.6))
        z += rng.uniform(0.38, 0.5) * height / 10
    # Leader: two crossed vertical cards at the top.
    for a in (0.0, math.pi / 2):
        t.card((0, 0, height - 1.4), (0, 0, 1), (math.cos(a), math.sin(a), 0), 1.5, 0.8, (0, 0, height - 2))
    return t


def pine(name, seed, height):
    t = Tree(name, seed)
    rng = t.rng
    lean = Vector((rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5), 0))
    top = Vector((0, 0, height * 0.9)) + lean
    t.limb((0, 0, -0.4), top, 0.34 * height / 12, 0.08, tile=1.0)
    crown = Vector((0, 0, height * 0.8)) + lean * 0.9
    for i in range(11):
        h = rng.uniform(0.55, 0.88) * height
        base = Vector((0, 0, h)) + lean * (h / (height * 0.9))
        a = i / 11 * math.tau * 2.0 + rng.uniform(-0.4, 0.4)
        out = Vector((math.cos(a), math.sin(a), rng.uniform(0.15, 0.6))).normalized()
        reach = rng.uniform(1.4, 2.8) * height / 12
        tip = base + out * reach
        t.limb(base, tip, 0.09, 0.03, sides=5)
        # Tufts along the outer half of each branch and at its end.
        for _ in range(6):
            p = base + out * reach * rng.uniform(0.3, 1.0)
            b = rng.uniform(0, math.tau)
            d = Vector((math.cos(b), math.sin(b), rng.uniform(0.3, 1.0))).normalized()
            side = d.cross(Vector((0, 0, 1)))
            if side.length < 1e-3:
                side = Vector((1, 0, 0))
            roll = rng.uniform(-0.6, 0.6)
            side = (side.normalized() * math.cos(roll) + Vector((0, 0, 1)) * math.sin(roll)).normalized()
            size = rng.uniform(1.5, 2.1) * height / 12
            t.card(p - d * size * 0.15, d, side, size, size, crown)
    for _ in range(5):
        b = rng.uniform(0, math.tau)
        d = Vector((math.cos(b) * 0.4, math.sin(b) * 0.4, 1)).normalized()
        t.card(top - Vector((0, 0, 0.9)), d, Vector((math.cos(b + 1.5), math.sin(b + 1.5), 0)), 1.5, 1.4, crown)
    return t


def broadleaf(name, seed, height, crown_w, crown_h, trunk_k, cards, card_size, trunk_r):
    t = Tree(name, seed)
    rng = t.rng
    crown = Vector((0, 0, height - crown_h))
    t.limb((0, 0, -0.4), (0, 0, height * trunk_k), trunk_r, trunk_r * 0.7, tile=0.9)
    for i in range(5):
        a = i / 5 * math.tau + rng.uniform(-0.3, 0.3)
        base = Vector((0, 0, height * trunk_k * rng.uniform(0.85, 1.0)))
        tip = crown + Vector((math.cos(a) * crown_w * 0.55, math.sin(a) * crown_w * 0.55, rng.uniform(-0.2, 0.6) * crown_h))
        t.limb(base, tip, trunk_r * 0.45, 0.05, sides=6)
    for _ in range(cards):
        # Points spread through the outer shell of an ellipsoid crown.
        while True:
            v = Vector((rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1)))
            if 0.35 < v.length <= 1.0:
                break
        v = v.normalized() * (0.7 + 0.3 * rng.random())
        p = crown + Vector((v.x * crown_w, v.y * crown_w, v.z * crown_h))
        normal = Vector((v.x, v.y, v.z * 1.4 + 0.3)).normalized()
        # Card faces outwards: its plane is spanned by two tangents of `normal`.
        tangent = normal.orthogonal().normalized()
        tangent = (Matrix.Rotation(rng.uniform(0, math.tau), 3, normal) @ tangent).normalized()
        bitangent = normal.cross(tangent)
        s = card_size * rng.uniform(0.8, 1.2)
        t.card(p - bitangent * s / 2, bitangent, tangent, s, s, crown)
    return t


def bush(name, seed):
    return broadleaf(name, seed, height=1.9, crown_w=1.1, crown_h=0.85, trunk_k=0.2,
                     cards=16, card_size=1.3, trunk_r=0.06)


def rock(name, seed, size, collection):
    rng = random.Random(seed)
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=3, radius=1.0)
    for v in bm.verts:
        d = v.co.normalized()
        bump = 1.0 + 0.22 * math.sin(d.x * 3.1 + seed) * math.cos(d.y * 2.7) + rng.uniform(-0.05, 0.05)
        v.co = Vector((d.x * size[0], d.y * size[1], d.z * size[2])) * bump
        v.co.z = max(v.co.z, -size[2] * 0.35)  # flat-ish bottom, half buried
    bm.normal_update()
    uv = bm.loops.layers.uv.new("UVMap")
    for f in bm.faces:
        f.smooth = True
        n = f.normal
        axis = max(range(3), key=lambda i: abs(n[i]))
        for loop in f.loops:
            p = loop.vert.co
            u, v = [(p.y, p.z), (p.x, p.z), (p.x, p.y)][axis]
            loop[uv].uv = (u / 4.0, v / 4.0)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    return obj


# --------------------------------------------------------------------------------------------

def main():
    no_render = "--no-render" in sys.argv
    bpy.ops.wm.read_factory_settings(use_empty=True)

    bake_card("spruce", "fir_tree_01", "twig", spruce_bough, (1.4, 2.5), (384, 688), 11,
              min_cells=110)
    # The pine atlas has just two needle branches; the rest is cones, bark and stretched UV bleed.
    bake_card("pine", "pine_tree_01", "twig", pine_tuft, (1.6, 1.6), (512, 512), 12,
              min_cells=500)
    # Leaves are joined by stems: erode them apart and use single leaves.
    bake_card("broadleaf", "tree_small_02", "leaves", leaf_clump, (1.6, 1.6), (512, 512), 13,
              min_cells=140, erode=3, green=1.08)

    # The trees live in the active scene: the glTF exporter only works reliably there.
    scene = bpy.context.scene
    col = bpy.data.collections.new("Vegetation")
    scene.collection.children.link(col)

    trees = [
        spruce("Spruce_A", 1, 11.0),
        spruce("Spruce_B", 2, 8.5),
        pine("Pine_A", 3, 13.0),
        pine("Pine_B", 4, 10.5),
        broadleaf("Oak_A", 5, 10.0, 3.6, 3.0, 0.45, 70, 2.1, 0.32),
        broadleaf("Oak_B", 6, 8.0, 2.9, 2.5, 0.42, 52, 1.9, 0.26),
        broadleaf("Birch_A", 7, 11.0, 1.9, 3.6, 0.55, 42, 1.6, 0.16),
        bush("Bush_A", 8),
    ]
    objs = []
    for t in trees:
        objs += t.finish(col)
    objs.append(rock("Rock_A", 9, (1.3, 1.0, 0.8), col))
    objs.append(rock("Rock_B", 10, (2.2, 1.7, 1.2), col))
    for o in objs:
        print(f"{o.name}: {len(o.data.polygons)} faces")

    os.makedirs(os.path.dirname(OUT_GLB), exist_ok=True)
    for o in objs:
        o.select_set(True)
    bpy.ops.export_scene.gltf(
        filepath=OUT_GLB,
        export_format="GLB",
        use_selection=True,
        export_materials="NONE",
        export_normals=True,
        export_tangents=True,
        export_texcoords=True,
        export_yup=True,
    )
    print(f"exported {OUT_GLB}")
    os.makedirs(os.path.dirname(OUT_BLEND), exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=OUT_BLEND, compress=True)

    if not no_render:
        render_preview(scene, objs)


def preview_material(name, tex_path, use_alpha):
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(tex_path, check_existing=True)
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    if use_alpha:
        nt.links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
    bsdf.inputs["Roughness"].default_value = 0.8
    return mat


def render_preview(scene, objs):
    sets = {
        "Spruce": ("fir_tree_01", "bark", "spruce"),
        "Pine": ("pine_tree_01", "bark", "pine"),
        "Oak": ("tree_small_02", "branch", "broadleaf"),
        "Birch": ("tree_small_02", "branch", "broadleaf"),
        "Bush": ("tree_small_02", "branch", "broadleaf"),
    }
    # Lay the assets out in a row.
    order = []
    for o in objs:
        key = o.name.rsplit("_", 1)[0] if o.name.endswith(("_Bark", "_Leaves")) else o.name
        if key not in order:
            order.append(key)
    for o in objs:
        key = o.name.rsplit("_", 1)[0] if o.name.endswith(("_Bark", "_Leaves")) else o.name
        o.location = (order.index(key) * 7.0 - 31.5, 0, 0)
        kind = o.name.split("_")[0]
        if kind == "Rock":
            o.data.materials.append(preview_material(
                "Rock", os.path.join(ROOT, "assets", "textures", "aerial_rocks_02", "diff.jpg"), False))
            continue
        set_name, bark, card = sets[kind]
        if o.name.endswith("_Bark"):
            o.data.materials.append(preview_material(f"{kind}_bark", os.path.join(TEX, set_name, f"{bark}_diff.jpg"), False))
        else:
            o.data.materials.append(preview_material(f"{kind}_leaves", os.path.join(CARDS, f"{card}.png"), True))

    ground_mesh = bpy.data.meshes.new("Ground")
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=60)
    bm.to_mesh(ground_mesh)
    bm.free()
    ground = bpy.data.objects.new("Ground", ground_mesh)
    gmat = bpy.data.materials.new("GroundMat")
    gmat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.09, 0.14, 0.04, 1)
    ground_mesh.materials.append(gmat)
    scene.collection.objects.link(ground)
    cam_data = bpy.data.cameras.new("Cam")
    cam = bpy.data.objects.new("Cam", cam_data)
    scene.collection.objects.link(cam)
    cam.location = (0.0, -46.0, 16.0)
    cam.rotation_euler = (Vector((0, 0, 5)) - cam.location).to_track_quat("-Z", "Y").to_euler()
    cam_data.lens = 35
    scene.camera = cam
    sun = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN"))
    sun.data.energy = 4.0
    sun.rotation_euler = (math.radians(45), 0, math.radians(-30))
    scene.collection.objects.link(sun)
    world = bpy.data.worlds.new("Sky")
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.55, 0.7, 0.9, 1)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.9
    scene.world = world
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = 1600
    scene.render.resolution_y = 700
    scene.render.filepath = OUT_PNG
    bpy.ops.render.render(write_still=True, scene=scene.name)


main()
