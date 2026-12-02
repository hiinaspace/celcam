"""Mono-eye dangerous-light shot: one Blender scene (game-visible meshes only), every layer and mask rendered from it.

blender -b --python scene.py -- <config.json>
Layers / masks (same camera, same scene, so they register by construction):
  held_flat.png  held cel guide: mech (eye removed) + near gantry, flat paint, no lines   (once)
  held_ink.png   Freestyle lines of the same over white                                  (once)
  held_key.png   key (moonlight) diffuse, white material, for the 影 split                (once)
  bg_flat.png / bg_key.png  far set (back wall, far pillars): paint + key light          (once)
  <t>_eye_flat.png / <t>_eye_ink.png  eye cel: mono-eye + housing, everything else holdout (per eye drawing)
  <t>_core.png   eye lens only (emissive), holdout elsewhere -> T-light pinhole mask      (per drawing)
  <t>_light.png  eye spot + local glow on white diffuse held set, lens black -> 照り返し  (per drawing)
"""
import bpy, bmesh, sys, json, math, mathutils, os
from bpy_extras.object_utils import world_to_camera_view

argv = sys.argv[sys.argv.index("--") + 1:]
C = json.load(open(argv[0]))
OUT = C["out"]; os.makedirs(OUT, exist_ok=True)
PASSES = C.get("passes", ["held", "bg", "eye"])
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath="/home/s/code/mech-vr/.local/models/halberd/p3.godot.glb")

# game default (viewer_data.json current_scene P3; skirt p1p_L7): armour + weapon layers of the default variant,
# plus the head frame, which carries the mono-eye seen through the visor slit.
DEFAULT = {"arm": "P3", "legs": "P3", "skirt": "L7", "chest": "P3", "head": "P3", "backpack": "P3", "weapons": "P3"}
kept = []
for o in list(bpy.data.objects):
    if o.type != "MESH":
        continue
    parts = o.name.split("__")
    asm, layer = (parts[0].split("_", 1) + [""])[:2]
    variants = parts[-1].split("-") if len(parts) > 1 else []
    if asm in DEFAULT and DEFAULT[asm] in variants and (layer in ("armour", "weapon") or o.name == "head_frame__P3"):
        kept.append(o.name)
    else:
        bpy.data.objects.remove(o, do_unlink=True)
print("KEPT", len(kept), kept)
sc = bpy.context.scene
rig = bpy.data.objects["halberd_rig"]
rig.animation_data_create()
rig.animation_data.action = bpy.data.actions[C.get("action", "s1_neutral_look")]
try:
    rig.animation_data.action_slot = rig.animation_data.action_suitable_slots[0]
except Exception:
    pass
sc.frame_set(C.get("frame", 6))
eye_pb = rig.pose.bones["head_eye"]

# split the faces skinned to head_eye (the sliding mono-eye + its housing) into their own object
fr = bpy.data.objects["head_frame__P3"]
gi = fr.vertex_groups["head_eye"].index
bpy.ops.object.select_all(action="DESELECT"); fr.select_set(True); bpy.context.view_layer.objects.active = fr
bpy.ops.object.mode_set(mode="EDIT"); bm = bmesh.from_edit_mesh(fr.data); dl = bm.verts.layers.deform.active
bpy.ops.mesh.select_all(action="DESELECT")
nsel = 0
for f in bm.faces:
    f.select = all(v[dl].get(gi, 0.0) > 0.5 for v in f.verts); nsel += f.select
bmesh.update_edit_mesh(fr.data); bpy.ops.mesh.separate(type="SELECTED"); bpy.ops.object.mode_set(mode="OBJECT")
eye_obj = next(o for o in sc.objects if o.name.startswith("head_frame__P3."))
eye_obj.name = "mono_eye"; print("EYE faces", nsel)
mech = [o for o in sc.objects if o.type == "MESH"]
# keep the evaluated pose as the static pose (actions off), then drive head_eye by hand
pose = {pb.name: (pb.location.copy(), pb.rotation_quaternion.copy(), pb.rotation_euler.copy(), pb.scale.copy()) for pb in rig.pose.bones}
rig.animation_data.action = None
for pb in rig.pose.bones:
    pb.location, pb.rotation_quaternion, pb.rotation_euler, pb.scale = pose[pb.name]

# --- set: near gantry (held cel) and far hangar (background) ---------------------------------------
near, far = [], []
def mkmat(name, col):
    m = bpy.data.materials.new(name); m.use_nodes = True
    m.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (*col, 1); return m
steel = mkmat("env_steel", (0.34, 0.35, 0.37)); dark = mkmat("env_dark", (0.16, 0.16, 0.18)); wallm = mkmat("env_wall", (0.22, 0.23, 0.26))
def box(name, loc, size, mat, group):
    bpy.ops.mesh.primitive_cube_add(size=1, location=loc)
    o = bpy.context.active_object; o.name = name; o.scale = size; o.data.materials.append(mat); group.append(o); return o
G = C.get("gantry_x", 2.75)
for side in (-1, 1):
    x = side * G
    box(f"arm_deck_{side}", (x, -2.6, 15.55), (1.3, 4.2, 0.22), steel, near)          # head-height maintenance arm
    box(f"arm_beam_{side}", (x, -2.6, 15.25), (0.5, 4.2, 0.35), dark, near)
    for k in range(4):
        box(f"arm_post_{side}_{k}", (x - side * 0.6, -0.9 - 1.15 * k, 16.05), (0.07, 0.07, 0.8), dark, near)
    box(f"arm_rail_{side}", (x - side * 0.6, -2.6, 16.45), (0.08, 4.2, 0.08), steel, near)
    box(f"arm_rail2_{side}", (x - side * 0.6, -2.6, 16.0), (0.05, 4.2, 0.05), steel, near)
    box(f"arm_lamp_{side}", (x, -4.55, 15.8), (0.3, 0.12, 0.3), dark, near)
    box(f"pillar_{side}", (side * 6.5, 1.5, 15.0), (1.0, 1.0, 14.0), dark, far)
    for k in range(5):
        box(f"strut_{side}_{k}", (side * 5.8, 1.5, 10.5 + 2.4 * k), (1.4, 0.3, 0.3), steel, far)
box("back_wall", (0, 7.0, 14.0), (26, 0.4, 18), wallm, far)
for k in range(9):
    box(f"wall_rib_{k}", (-12 + 3 * k, 6.7, 14.0), (0.4, 0.4, 18), dark, far)
for k in range(4):
    box(f"wall_beam_{k}", (0, 6.6, 9.0 + 3.5 * k), (26, 0.5, 0.35), steel, far)
held = mech + near

# --- camera ---------------------------------------------------------------------------------------------
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); sc.collection.objects.link(cam); sc.camera = cam
cam.data.lens = C["cam"].get("lens", 50); cam.data.clip_start = 0.1; cam.data.clip_end = 200
cam.location = C["cam"]["loc"]
d = mathutils.Vector(C["cam"]["tgt"]) - cam.location
cam.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
sc.render.resolution_x, sc.render.resolution_y = C["res"]
sc.render.engine = "BLENDER_EEVEE" if "BLENDER_EEVEE" in [e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items] else "BLENDER_EEVEE_NEXT"
sc.view_settings.view_transform = "Standard"; sc.render.film_transparent = True
sc.render.image_settings.color_depth = "16"
sc.eevee.taa_render_samples = C.get("samples", 64)

# --- materials --------------------------------------------------------------------------------------------
BASE = {}
for m in bpy.data.materials:
    col = (0.62, 0.68, 0.76, 1)
    if m.use_nodes:
        b = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if b is not None and not b.inputs["Base Color"].is_linked:
            col = tuple(b.inputs["Base Color"].default_value)
    BASE[m.name] = col
def is_lens(m): return "emissive" in m.name
hold = bpy.data.materials.new("_holdout"); hold.use_nodes = True
for n in list(hold.node_tree.nodes): hold.node_tree.nodes.remove(n)
_h = hold.node_tree.nodes.new("ShaderNodeHoldout"); _o = hold.node_tree.nodes.new("ShaderNodeOutputMaterial")
hold.node_tree.links.new(_h.outputs[0], _o.inputs[0])
def tree(m, kind):
    m.use_nodes = True; nt = m.node_tree
    for n in list(nt.nodes): nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    def emit(c):
        e = nt.nodes.new("ShaderNodeEmission"); e.inputs[0].default_value = c; nt.links.new(e.outputs[0], out.inputs[0])
    if kind == "flat":
        emit(BASE[m.name])
    elif kind == "inkbase":
        emit((1, 1, 1, 1))
    elif kind == "core":
        emit((1, 1, 1, 1) if is_lens(m) else (0, 0, 0, 1))
    elif kind == "white":
        if is_lens(m):
            emit((0, 0, 0, 1))
        else:
            dfs = nt.nodes.new("ShaderNodeBsdfDiffuse"); dfs.inputs[0].default_value = (1, 1, 1, 1); nt.links.new(dfs.outputs[0], out.inputs[0])
ORIG = {}
def setup(kind, visible, holdout=()):
    """kind for visible objects' materials; holdout objects cut alpha; everything else hidden."""
    for o in sc.objects:
        if o.type != "MESH":
            continue
        o.hide_render = o not in visible and o not in holdout
        if o.name not in ORIG:
            ORIG[o.name] = [s.material for s in o.material_slots]
        for i, s in enumerate(o.material_slots):
            s.link = "OBJECT"
            s.material = hold if o in holdout else ORIG[o.name][i]
    for m in bpy.data.materials:
        if m is not hold:
            tree(m, kind)

# --- lights --------------------------------------------------------------------------------------------------
def add_light(name, kind, energy, size=None, spot=None, reach=None):
    L = bpy.data.lights.new(name, kind); L.energy = energy
    if size is not None: L.shadow_soft_size = size
    if spot is not None: L.spot_size = math.radians(spot); L.spot_blend = C.get("spot_blend", 0.3)
    if reach is not None: L.use_custom_distance = True; L.cutoff_distance = reach
    o = bpy.data.objects.new(name, L); sc.collection.objects.link(o); return o
key = add_light("key", "SUN", 3.0); key.rotation_euler = [math.radians(v) for v in C.get("key_rot", (60, -25, -35))]
eye_spot = add_light("eye_spot", "SPOT", C.get("spot_w", 5000.0), size=0.12, spot=C.get("cone", 40))
eye_pt = add_light("eye_glow", "POINT", C.get("point_w", 100.0), size=0.2, reach=C.get("glow_reach", 1.4))
EYE_REST = mathutils.Vector((0.0, -1.22, 16.83))
def pose_eye(th):
    eye_pb.rotation_mode = "XYZ"; eye_pb.rotation_euler = (0, math.radians(th), 0)  # yaw about the bone axis (world up)
    bpy.context.view_layer.update()
    M = rig.matrix_world @ eye_pb.matrix @ eye_pb.bone.matrix_local.inverted() @ rig.matrix_world.inverted()
    p = M @ EYE_REST; dv = (M.to_3x3() @ mathutils.Vector((0, -1, 0))).normalized()
    eye_spot.location = p + dv * 0.02; eye_spot.rotation_euler = dv.to_track_quat("-Z", "Y").to_euler()
    eye_pt.location = p + dv * 0.12
    return p, dv
def lights(k, e):
    key.hide_render = not k; eye_spot.hide_render = not e; eye_pt.hide_render = not e

# --- freestyle -------------------------------------------------------------------------------------------------
vl = sc.view_layers[0]
sc.render.line_thickness_mode = "ABSOLUTE"; sc.render.line_thickness = C.get("line", 1.5)
ls = vl.freestyle_settings.linesets[0] if vl.freestyle_settings.linesets else vl.freestyle_settings.linesets.new("ink")
ls.select_by_visibility = True; ls.select_by_edge_types = True
ls.select_silhouette = True; ls.select_border = True; ls.select_crease = True; ls.select_external_contour = True
if ls.linestyle is None: ls.linestyle = bpy.data.linestyles.new("ink")
ls.linestyle.color = (0, 0, 0); ls.linestyle.thickness = C.get("line", 1.5)
vl.freestyle_settings.crease_angle = math.radians(C.get("crease", 140))
def render(path, ink=False):
    sc.render.use_freestyle = ink
    sc.render.filepath = path; bpy.ops.render.render(write_still=True); print("WROTE", path)

held_wo_eye = [o for o in held if o is not eye_obj]
if "held" in PASSES:
    pose_eye(C.get("held_theta", 0.0))
    lights(False, False); setup("flat", held_wo_eye); render(f"{OUT}/held_flat.png")
    setup("inkbase", held_wo_eye); render(f"{OUT}/held_ink.png", ink=True)
    lights(True, False); setup("white", held_wo_eye); render(f"{OUT}/held_key.png")
if "bg" in PASSES:
    lights(False, False); setup("flat", far); render(f"{OUT}/bg_flat.png")
    lights(True, False); setup("white", far); render(f"{OUT}/bg_key.png")
# light rig: each light alone on the white held set (and far set), combined in post into tone levels
RIG = []
for L in C.get("rig", []):
    o = add_light("rig_" + L["name"], "SUN", L.get("energy", 3.0)); o.data.angle = math.radians(L.get("soft_deg", 2.0))
    o.rotation_euler = mathutils.Vector(L["dir"]).to_track_quat("-Z", "Y").to_euler(); o.hide_render = True; RIG.append(o)
if "rig" in PASSES and RIG:
    pose_eye(C.get("held_theta", 0.0)); lights(False, False)
    for o in RIG:
        o.hide_render = False
        setup("white", held_wo_eye); render(f"{OUT}/rig_{o.name[4:]}.png")
        setup("white", far); render(f"{OUT}/rigbg_{o.name[4:]}.png")
        o.hide_render = True
info = {"cam": list(cam.location), "res": C["res"], "thetas": {}}
for th in C["thetas"]:
    p, dv = pose_eye(th); tag = f"t{th:+06.1f}".replace("+", "p").replace("-", "m")
    if "eye" in PASSES:
        lights(False, False); setup("flat", [eye_obj], holdout=held_wo_eye); render(f"{OUT}/{tag}_eye_flat.png")
        setup("inkbase", [eye_obj], holdout=held_wo_eye); render(f"{OUT}/{tag}_eye_ink.png", ink=True)
        setup("core", [eye_obj], holdout=held_wo_eye); render(f"{OUT}/{tag}_core.png")
        lights(False, True); setup("white", held); render(f"{OUT}/{tag}_light.png")
    uv = world_to_camera_view(sc, cam, p); tocam = (cam.location - p).normalized()
    info["thetas"][tag] = {"theta": th, "eye": list(p), "dir": list(dv), "uv": [uv.x, 1 - uv.y], "cos_to_cam": dv.dot(tocam)}
json.dump(info, open(f"{OUT}/info.json", "w"), indent=1)
