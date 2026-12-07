"""Townspeople for Dolina: a man, a woman and a child, built with MPFB (MakeHuman for Blender).

Needs the MPFB extension and its MakeHuman system asset pack (all assets CC0). Run headless
(does not touch any open scene):
    blender -b --factory-startup -P tools/blender/people_generate.py

For every person:
  1. MPFB builds the body from macro sliders (gender, age, height...) with the "game_engine"
     skeleton, clothes, shoes, hair, eyes and eyebrows.
  2. Hidden body parts under the clothes are cut away, heavy meshes are decimated, and all
     parts are joined into one skinned mesh.
  3. Every part's texture is baked into one 1024 px atlas (colour + alpha, normal map), so a
     person is a single mesh with a single material: one draw call, which matters for crowds.
  4. A walk cycle is keyed on the skeleton: hip, knee, ankle, pelvis, spine and arm curves,
     with the pelvis lowered every frame so the lower foot touches the ground.

Produces:
    assets/models/people/<key>.glb              skinned mesh + "Walk" animation (no materials)
    assets/textures/people/<key>_diff.png       atlas colour, alpha = hair / eyebrow cut-outs
    assets/textures/people/<key>_nor.png        atlas normal map (OpenGL convention)
    assets/models/people/people.txt             "<key> <stride m>": distance per walk cycle
    art/people.blend                            the generated scene, for inspection
    docs/people_blender.png                     preview (skip with `-- --no-render`)
"""

import math
import os
import sys

import addon_utils
import bpy
import numpy as np
from mathutils import Quaternion, Vector

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT_MODELS = os.path.join(ROOT, "assets", "models", "people")
OUT_TEX = os.path.join(ROOT, "assets", "textures", "people")
OUT_BLEND = os.path.join(ROOT, "art", "people.blend")
OUT_PNG = os.path.join(ROOT, "docs", "people_blender.png")

ATLAS = 1024
FPS = 30
CYCLE = 30  # frames per walk cycle (two steps)
HIP_SWING = 21.0  # degrees either side of the hip's mean angle

PEOPLE = [
    {
        "key": "man",
        "phenotype": {"gender": 1.0, "age": 0.5, "muscle": 0.6, "weight": 0.55, "proportions": 0.6,
                      "height": 0.62, "cupsize": 0.5, "firmness": 0.5,
                      "race": {"asian": 0.0, "caucasian": 1.0, "african": 0.0}},
        "skin": "young_caucasian_male",
        "eyes": "brown",
        "eyebrows": "eyebrow001",
        "hair": "short02",
        "clothes": ["male_casualsuit05", "shoes01"],
    },
    {
        "key": "woman",
        "phenotype": {"gender": 0.0, "age": 0.45, "muscle": 0.45, "weight": 0.45, "proportions": 0.6,
                      "height": 0.5, "cupsize": 0.5, "firmness": 0.6,
                      "race": {"asian": 0.0, "caucasian": 1.0, "african": 0.0}},
        "skin": "young_caucasian_female",
        "eyes": "bluegreen",
        "eyebrows": "eyebrow010",
        "hair": "ponytail01",
        "clothes": ["female_elegantsuit01", "shoes03"],
    },
    {
        "key": "child",
        "phenotype": {"gender": 0.9, "age": 0.14, "muscle": 0.5, "weight": 0.5, "proportions": 0.5,
                      "height": 0.5, "cupsize": 0.5, "firmness": 0.5,
                      "race": {"asian": 0.0, "caucasian": 1.0, "african": 0.0}},
        "skin": "young_caucasian_male",
        "eyes": "blue",
        "eyebrows": "eyebrow001",
        "hair": "short04",
        "clothes": ["male_casualsuit06", "shoes05"],
    },
]

# Faces kept by the decimation, per part (hair cards are left alone: thinning them leaves holes).
DECIMATE = {"body": 0.35, "shoes": 0.35, "clothes": 0.6}


def enable_mpfb():
    addon_utils.enable("bl_ext.blender_org.mpfb", default_set=True)
    from bl_ext.blender_org.mpfb.services.humanservice import HumanService
    from bl_ext.blender_org.mpfb.services.locationservice import LocationService
    return HumanService, LocationService


def clear_scene():
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)


# --------------------------------------------------------------------------------------------
# 1. Build the human
# --------------------------------------------------------------------------------------------

def build_human(HumanService, spec):
    info = {
        "name": spec["key"].capitalize(),
        "phenotype": spec["phenotype"],
        "rig": "game_engine",
        "eyes": "low-poly/low-poly.mhclo",
        "eyebrows": f"{spec['eyebrows']}/{spec['eyebrows']}.mhclo",
        "hair": f"{spec['hair']}/{spec['hair']}.mhclo",
        "proxy": "",
        "clothes": [f"{c}/{c}.mhclo" for c in spec["clothes"]],
        "skin_mhmat": f"{spec['skin']}/{spec['skin']}.mhmat",
        "skin_material_type": "GAMEENGINE",
        "eyes_material_type": "MAKESKIN",
        "clothes_material_type": "MAKESKIN",
        "targets": [],
    }
    settings = HumanService.get_default_deserialization_settings()
    settings["subdiv_levels"] = 0
    basemesh = HumanService.deserialize_from_dict(info, settings)
    rig = basemesh.parent
    assert rig and rig.type == "ARMATURE", "MPFB did not add the skeleton"
    return rig, basemesh


def parse_mhmat(path):
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.split(None, 1)
            if len(parts) == 2 and parts[0] in ("diffuseTexture", "normalmapTexture"):
                out[parts[0]] = os.path.join(os.path.dirname(path), parts[1].strip())
    return out


def part_info(data_dir, spec, obj):
    """(kind, mhmat path) for one of the human's meshes, from its name `<Name>.<asset>`."""
    asset = obj.name.split(".", 1)[1]
    if asset == "body":
        return "body", os.path.join(data_dir, "skins", spec["skin"], spec["skin"] + ".mhmat")
    if asset == "low-poly":
        return "eyes", os.path.join(data_dir, "eyes", "materials", spec["eyes"] + ".mhmat")
    for kind in ("clothes", "hair", "eyebrows"):
        p = os.path.join(data_dir, kind, asset, asset + ".mhmat")
        if os.path.exists(p):
            if kind == "clothes" and asset.startswith("shoes"):
                kind = "shoes"
            return kind, p
    raise RuntimeError(f"unknown part {obj.name}")


def select_only(obj):
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


def prepare_part(obj, kind):
    """Bakes shape keys and masks into the mesh, decimates it, leaves one UV map 'orig'."""
    select_only(obj)
    if obj.data.shape_keys:
        bpy.ops.object.shape_key_remove(all=True, apply_mix=True)
    for m in list(obj.modifiers):
        if m.type == "ARMATURE":
            obj.modifiers.remove(m)
    for m in list(obj.modifiers):
        bpy.ops.object.modifier_apply(modifier=m.name)
    ratio = DECIMATE.get(kind)
    if ratio:
        m = obj.modifiers.new("Decimate", "DECIMATE")
        m.ratio = ratio
        m.use_collapse_triangulate = False
        bpy.ops.object.modifier_apply(modifier=m.name)
    uvs = obj.data.uv_layers
    while len(uvs) > 1:
        uvs.remove(uvs[-1])
    uvs[0].name = "orig"


def source_material(name, mhmat):
    """Emission material showing the part's texture; the bake passes rewire it."""
    tex = parse_mhmat(mhmat)
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    nt.nodes.clear()
    uv = nt.nodes.new("ShaderNodeUVMap")
    uv.uv_map = "orig"
    img = nt.nodes.new("ShaderNodeTexImage")
    img.name = "diffuse"
    img.image = bpy.data.images.load(tex["diffuseTexture"], check_existing=True)
    nt.links.new(uv.outputs["UV"], img.inputs["Vector"])
    nor = None
    if "normalmapTexture" in tex:
        nor = nt.nodes.new("ShaderNodeTexImage")
        nor.name = "normal"
        nor.image = bpy.data.images.load(tex["normalmapTexture"], check_existing=True)
        nor.image.colorspace_settings.name = "Non-Color"
        nt.links.new(uv.outputs["UV"], nor.inputs["Vector"])
    emit = nt.nodes.new("ShaderNodeEmission")
    emit.name = "emit"
    nmap = nt.nodes.new("ShaderNodeNormalMap")
    nmap.name = "nmap"
    nmap.uv_map = "orig"
    if nor:
        nt.links.new(nor.outputs["Color"], nmap.inputs["Color"])
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.name = "bsdf"
    nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.name = "out"
    target = nt.nodes.new("ShaderNodeTexImage")
    target.name = "target"
    nt.nodes.active = target
    return mat


def merge_parts(rig, data_dir, spec):
    parts = [o for o in rig.children if o.type == "MESH"]
    for obj in parts:
        kind, mhmat = part_info(data_dir, spec, obj)
        prepare_part(obj, kind)
        mat = source_material(f"src_{obj.name}", mhmat)
        obj.data.materials.clear()
        obj.data.materials.append(mat)
    bpy.ops.object.select_all(action="DESELECT")
    body = next(o for o in parts if o.name.endswith(".body"))
    for o in parts:
        o.select_set(True)
    bpy.context.view_layer.objects.active = body
    bpy.ops.object.join()
    body.name = spec["key"].capitalize() + "_Mesh"
    mod = body.modifiers.new("Armature", "ARMATURE")
    mod.object = rig
    return body


# --------------------------------------------------------------------------------------------
# 2. Atlas bake
# --------------------------------------------------------------------------------------------

def atlas_uv(mesh):
    uvs = mesh.data.uv_layers
    atlas = uvs.new(name="atlas")
    uvs.active = atlas
    uvs["orig"].active_render = True
    select_only(mesh)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(66), island_margin=0.004, area_weight=0.0)
    bpy.ops.object.mode_set(mode="OBJECT")


def bake(mesh, key):
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 4
    scene.render.bake.margin = 8
    images = {}
    for name, space in (("col", "sRGB"), ("alpha", "Non-Color"), ("nor", "Non-Color")):
        img = bpy.data.images.new(f"{key}_{name}", ATLAS, ATLAS, alpha=False)
        img.colorspace_settings.name = space
        images[name] = img
    mats = [s.material for s in mesh.material_slots]

    def wire(pass_name):
        for mat in mats:
            nt = mat.node_tree
            n = nt.nodes
            for link in list(n["out"].inputs["Surface"].links):
                nt.links.remove(link)
            for link in list(n["emit"].inputs["Color"].links):
                nt.links.remove(link)
            if pass_name == "nor":
                nt.links.new(n["bsdf"].outputs["BSDF"], n["out"].inputs["Surface"])
            else:
                socket = "Color" if pass_name == "col" else "Alpha"
                nt.links.new(n["diffuse"].outputs[socket], n["emit"].inputs["Color"])
                nt.links.new(n["emit"].outputs["Emission"], n["out"].inputs["Surface"])
            n["target"].image = images[pass_name]
            n.active = n["target"]

    select_only(mesh)
    for pass_name, bake_type in (("col", "EMIT"), ("alpha", "EMIT"), ("nor", "NORMAL")):
        wire(pass_name)
        bpy.ops.object.bake(type=bake_type, normal_space="TANGENT", uv_layer="atlas")

    def pixels(img):
        a = np.empty(ATLAS * ATLAS * 4, dtype=np.float32)
        img.pixels.foreach_get(a)
        return a.reshape(ATLAS, ATLAS, 4)

    col, alpha, nor = pixels(images["col"]), pixels(images["alpha"]), pixels(images["nor"])
    rgba = col.copy()
    rgba[..., 3] = alpha[..., 0]
    os.makedirs(OUT_TEX, exist_ok=True)
    diff = save_png(f"{key}_diff", rgba, "sRGB", os.path.join(OUT_TEX, f"{key}_diff.png"))
    nor[..., 3] = 1.0
    norm = save_png(f"{key}_nor", nor, "Non-Color", os.path.join(OUT_TEX, f"{key}_nor.png"))
    for img in images.values():
        bpy.data.images.remove(img)
    return diff, norm


def save_png(name, px, space, path):
    img = bpy.data.images.new(name, ATLAS, ATLAS, alpha=True)
    img.colorspace_settings.name = space
    img.pixels.foreach_set(px.ravel())
    img.filepath_raw = path
    img.file_format = "PNG"
    img.save()
    return img


def final_material(mesh, key, diff, norm):
    """The material the game rebuilds from the two atlas textures (used here for the preview)."""
    for slot in mesh.material_slots:
        if slot.material:
            bpy.data.materials.remove(slot.material)
    mesh.data.materials.clear()
    uvs = mesh.data.uv_layers
    uvs.remove(uvs["orig"])
    mat = bpy.data.materials.new(key)
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = diff
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
    ntex = nt.nodes.new("ShaderNodeTexImage")
    ntex.image = norm
    nmap = nt.nodes.new("ShaderNodeNormalMap")
    nt.links.new(ntex.outputs["Color"], nmap.inputs["Color"])
    nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
    bsdf.inputs["Roughness"].default_value = 0.75
    mesh.data.materials.append(mat)


# --------------------------------------------------------------------------------------------
# 3. Walk cycle
# --------------------------------------------------------------------------------------------

def bump(t, centre, width):
    """Smooth periodic bump on the unit cycle."""
    d = (t - centre + 0.5) % 1.0 - 0.5
    return math.exp(-0.5 * (d / width) ** 2)


def leg_curves(t):
    """(hip flexion, knee flexion, ankle dorsiflexion) in degrees; heel strike at t = 0."""
    hip = 3.0 + HIP_SWING * math.cos(2 * math.pi * t)
    knee = 4.0 + 14.0 * bump(t, 0.1, 0.06) + 58.0 * bump(t, 0.72, 0.11)
    ankle = -6.0 * bump(t, 0.06, 0.05) + 8.0 * bump(t, 0.4, 0.1) - 16.0 * bump(t, 0.62, 0.06) + 4.0 * bump(t, 0.85, 0.1)
    return hip, knee, ankle


def walk_cycle(rig, key):
    bones = rig.data.bones
    pose = rig.pose.bones
    rest = {b.name: b.matrix_local.to_quaternion() for b in bones}
    head = lambda n: bones[n].head_local.copy()
    tail = lambda n: bones[n].tail_local.copy()
    up = Vector((0, 0, 1))
    fwd = (head("ball_l") - head("foot_l"))
    fwd.z = 0
    fwd.normalize()
    right = fwd.cross(up).normalized()
    hip_h = head("thigh_l").z
    scale = hip_h / 0.95

    def local(name, q_arm):
        b = rest[name]
        return b.inverted() @ q_arm @ b

    def about(axis, deg):
        return Quaternion(axis, math.radians(deg))

    # Arms hang down from the A pose; the forearms, bent forward in the A pose, are
    # straightened along the upper arm first (the elbow bend is added per frame).
    arm_down, forearm_straight = {}, {}
    for side, out in (("l", -right), ("r", right)):
        d0 = (tail(f"upperarm_{side}") - head(f"upperarm_{side}")).normalized()
        d1 = (-up * 0.96 + out * 0.2 + fwd * 0.02).normalized()
        arm_down[side] = d0.rotation_difference(d1)
        lower = (tail(f"lowerarm_{side}") - head(f"lowerarm_{side}")).normalized()
        forearm_straight[side] = (arm_down[side] @ lower).rotation_difference(d1)

    # Points under each foot, fixed in the foot bones, to keep the lower foot on the ground.
    sole = {}
    for side in ("l", "r"):
        f, b = head(f"foot_{side}"), head(f"ball_{side}")
        heel = Vector((f.x, f.y, b.z)) - fwd * 0.05 * scale
        sole[side] = [(f"foot_{side}", heel), (f"ball_{side}", b), (f"ball_{side}", tail(f"ball_{side}"))]
    ground = min(p.z for pts in sole.values() for _, p in pts)

    for pb in pose:
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = Quaternion()
        pb.location = Vector()

    rig.animation_data_create()
    action = bpy.data.actions.new("Walk")
    rig.animation_data.action = action
    keyed = ["pelvis", "spine_01", "spine_02", "neck_01", "head"]
    for side in ("l", "r"):
        keyed += [f"thigh_{side}", f"calf_{side}", f"foot_{side}", f"upperarm_{side}", f"lowerarm_{side}", f"hand_{side}"]

    for frame in range(CYCLE + 1):
        t = (frame % CYCLE) / CYCLE
        c = math.cos(2 * math.pi * t)
        q = {}
        # Pelvis turns with the forward leg and tips towards the swing side.
        q["pelvis"] = about(up, -4.0 * c) @ about(fwd, 2.5 * math.sin(2 * math.pi * t))
        q["spine_01"] = about(right, -3.0)  # slight forward lean
        q["spine_02"] = about(up, 6.0 * c)
        q["neck_01"] = about(up, -1.0 * c)
        q["head"] = about(right, 2.0)
        for side, phase in (("l", 0.0), ("r", 0.5)):
            hip, knee, ankle = leg_curves((t + phase) % 1.0)
            q[f"thigh_{side}"] = about(right, hip)
            q[f"calf_{side}"] = about(right, -knee)
            q[f"foot_{side}"] = about(right, ankle)
            # Arms swing against the legs; the elbow bends more on the forward swing.
            swing = -14.0 * math.cos(2 * math.pi * ((t + phase) % 1.0)) + 2.0
            down = arm_down[side]
            elbow = about(right, 12.0 + 0.8 * max(swing, 0.0)) @ forearm_straight[side]
            q[f"upperarm_{side}"] = about(right, swing) @ down
            q[f"lowerarm_{side}"] = down.inverted() @ elbow @ down
            q[f"hand_{side}"] = Quaternion()
        for name in keyed:
            pose[name].rotation_quaternion = local(name, q[name])
        sway = -right * (0.012 * scale * math.sin(2 * math.pi * t))
        pose["pelvis"].location = rest["pelvis"].inverted() @ sway
        bpy.context.view_layer.update()
        low = min(
            (pose[b].matrix @ bones[b].matrix_local.inverted() @ p).z for pts in sole.values() for b, p in pts
        )
        pose["pelvis"].location = rest["pelvis"].inverted() @ (sway + up * (ground - low))
        for name in keyed:
            pose[name].keyframe_insert("rotation_quaternion", frame=frame)
        pose["pelvis"].keyframe_insert("location", frame=frame)

    # Distance the body travels per cycle so the feet don't slide: two steps, each as long as
    # the stance foot sweeps back between heel strikes.
    stride = 2.0 * hip_h * 2.0 * math.sin(math.radians(HIP_SWING)) * math.cos(math.radians(3.0))
    return stride


# --------------------------------------------------------------------------------------------
# 4. Export and preview
# --------------------------------------------------------------------------------------------

def export(rig, mesh, key):
    os.makedirs(OUT_MODELS, exist_ok=True)
    bpy.ops.object.select_all(action="DESELECT")
    rig.select_set(True)
    mesh.select_set(True)
    bpy.context.view_layer.objects.active = rig
    bpy.context.scene.frame_set(0)
    bpy.ops.export_scene.gltf(
        filepath=os.path.join(OUT_MODELS, f"{key}.glb"),
        export_format="GLB",
        use_selection=True,
        export_materials="NONE",
        export_tangents=True,
        export_skins=True,
        export_morph=False,
        export_animations=True,
        export_animation_mode="ACTIONS",
        export_force_sampling=True,
        export_frame_range=False,
        export_def_bones=False,
        export_extras=False,
    )


def render_preview(people):
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 64
    scene.render.resolution_x, scene.render.resolution_y = 1400, 900
    scene.frame_set(4)
    world = bpy.data.worlds.new("World")
    world.color = (0.55, 0.6, 0.65)
    scene.world = world
    sun = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN"))
    sun.data.energy = 4.0
    sun.rotation_euler = (math.radians(50), 0, math.radians(30))
    scene.collection.objects.link(sun)
    ground = bpy.data.meshes.new("Ground")
    ground.from_pydata([(-6, -6, 0), (6, -6, 0), (6, 6, 0), (-6, 6, 0)], [], [(0, 1, 2, 3)])
    g = bpy.data.objects.new("Ground", ground)
    gm = bpy.data.materials.new("Ground")
    gm.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.35, 0.34, 0.32, 1)
    g.data.materials.append(gm)
    scene.collection.objects.link(g)
    cam = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
    cam.data.lens = 50
    cam.location = (2.2, -6.0, 1.6)
    cam.rotation_euler = (math.radians(83), 0, math.radians(20))
    scene.collection.objects.link(cam)
    scene.camera = cam
    scene.render.filepath = OUT_PNG
    bpy.ops.render.render(write_still=True)


def main():
    HumanService, LocationService = enable_mpfb()
    data_dir = LocationService.get_user_data()
    clear_scene()
    bpy.context.scene.render.fps = FPS
    strides = []
    built = []
    for k, spec in enumerate(PEOPLE):
        rig, _ = build_human(HumanService, spec)
        mesh = merge_parts(rig, data_dir, spec)
        atlas_uv(mesh)
        diff, norm = bake(mesh, spec["key"])
        final_material(mesh, spec["key"], diff, norm)
        stride = walk_cycle(rig, spec["key"])
        export(rig, mesh, spec["key"])
        tris = sum(len(p.vertices) - 2 for p in mesh.data.polygons)
        print(f"PERSON {spec['key']}: {tris} triangles, {len(rig.data.bones)} bones, stride {stride:.3f} m")
        strides.append((spec["key"], stride))
        rig.location.x = (k - 1) * 0.9
        built.append(rig)
    with open(os.path.join(OUT_MODELS, "people.txt"), "w", encoding="utf-8") as f:
        f.write("# key  stride (m travelled per walk cycle); written by tools/blender/people_generate.py\n")
        for key, stride in strides:
            f.write(f"{key} {stride:.4f}\n")
    os.makedirs(os.path.dirname(OUT_BLEND), exist_ok=True)
    if "--no-render" not in sys.argv:
        render_preview(built)
    bpy.ops.wm.save_as_mainfile(filepath=OUT_BLEND)


main()
