"""Cel-style render of the mech: 2-tone toon (Shader to RGB -> constant ramp) + Freestyle ink, transparent bg.
blender -b --python toon.py -- <action> <frame> <out.png>"""
import bpy, sys, math, mathutils
argv = sys.argv[sys.argv.index("--") + 1:]; action, frame, out = argv[0], int(argv[1]), argv[2]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath="/home/s/code/mech-vr/.local/models/halberd/p3.godot.glb")
# keep what the game shows by default (viewer_data.json assemblies: P3 everywhere except the L7 skirt;
# ARMOUR on, INTERNALS off): armour + weapons layers of the default variant; drop blockout/ghost/frame/package
DEFAULT = {"arm": "P3", "legs": "P3", "skirt": "L7", "chest": "P3", "head": "P3", "backpack": "P3", "weapons": "P3"}
kept = []
for o in list(bpy.data.objects):
    if o.type != "MESH":
        continue
    parts = o.name.split("__")
    asm, layer = (parts[0].split("_", 1) + [""])[:2]
    variants = parts[-1].split("-") if len(parts) > 1 else []
    ok = asm in DEFAULT and layer in ("armour", "weapon") and DEFAULT[asm] in variants
    if ok:
        kept.append(o.name)
    else:
        bpy.data.objects.remove(o, do_unlink=True)
print("KEPT", len(kept), kept)
sc = bpy.context.scene
rig = bpy.data.objects["halberd_rig"]
if rig.animation_data is None:
    rig.animation_data_create()
rig.animation_data.action = bpy.data.actions[action]
try:
    rig.animation_data.action_slot = rig.animation_data.action_suitable_slots[0]
except Exception:
    pass
sc.frame_set(frame)
# toon material on every mesh, keeping each material's base colour
for mat in list(bpy.data.materials):
    mat.use_nodes = True
    nt = mat.node_tree; base = (0.62, 0.68, 0.76, 1)
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is not None and not bsdf.inputs["Base Color"].is_linked:
        base = tuple(bsdf.inputs["Base Color"].default_value)
    for n in list(nt.nodes): nt.nodes.remove(n)
    out_n = nt.nodes.new("ShaderNodeOutputMaterial"); diff = nt.nodes.new("ShaderNodeBsdfDiffuse")
    s2r = nt.nodes.new("ShaderNodeShaderToRGB"); ramp = nt.nodes.new("ShaderNodeValToRGB"); mix = nt.nodes.new("ShaderNodeMix")
    emit = nt.nodes.new("ShaderNodeEmission"); gray = nt.nodes.new("ShaderNodeRGBToBW")
    diff.inputs["Color"].default_value = (1, 1, 1, 1)
    nt.links.new(diff.outputs[0], s2r.inputs[0]); nt.links.new(s2r.outputs["Color"], gray.inputs[0]); nt.links.new(gray.outputs[0], ramp.inputs[0])
    ramp.color_ramp.interpolation = "CONSTANT"
    ramp.color_ramp.elements[0].position = 0.0; ramp.color_ramp.elements[0].color = (0.55, 0.55, 0.62, 1)
    ramp.color_ramp.elements[1].position = 0.18; ramp.color_ramp.elements[1].color = (1, 1, 1, 1)
    mix.data_type = "RGBA"; mix.blend_type = "MULTIPLY"; mix.inputs[0].default_value = 1.0
    nt.links.new(ramp.outputs[0], mix.inputs[6]); mix.inputs[7].default_value = base
    emit.inputs[0].default_value = (0, 0, 0, 1); nt.links.new(emit.outputs[0], out_n.inputs[0])
# light: sun from upper right; camera low 3/4 front looking up
sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN")); sc.collection.objects.link(sun)
sun.data.energy = 4.0; sun.rotation_euler = (math.radians(50), math.radians(-25), math.radians(35))
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); sc.collection.objects.link(cam); sc.camera = cam
cam.data.lens = float(argv[5]) if len(argv) > 5 else 35
cam.location = tuple(float(v) for v in argv[3].split(","))
tgt = mathutils.Vector(tuple(float(v) for v in argv[4].split(","))); d = tgt - cam.location
cam.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
sc.render.engine = "BLENDER_EEVEE" if "BLENDER_EEVEE" in [e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items] else "BLENDER_EEVEE_NEXT"
sc.render.resolution_x, sc.render.resolution_y = 1536, 1024
sc.render.film_transparent = True
sc.world = bpy.data.worlds.new('w'); sc.world.color = (0, 0, 0)
sc.view_settings.view_transform = "Standard"
sc.render.use_freestyle = True; sc.render.line_thickness_mode = "ABSOLUTE"; sc.render.line_thickness = 1.6
vl = sc.view_layers[0]; ls = vl.freestyle_settings.linesets[0] if vl.freestyle_settings.linesets else vl.freestyle_settings.linesets.new("ink")
ls.select_by_visibility = False; ls.select_by_edge_types = True
ls.select_silhouette = True; ls.select_border = True; ls.select_crease = True; ls.select_external_contour = True
if ls.linestyle is None:
    ls.linestyle = bpy.data.linestyles.new("ink")
ls.linestyle.color = (1, 1, 1); ls.linestyle.thickness = 1.6
vl.freestyle_settings.crease_angle = math.radians(145)
import os
n = int(argv[6]) if len(argv) > 6 else 12; R = float(argv[7]) if len(argv) > 7 else 30.0
for k in range(n):
    a = 2 * math.pi * k / n
    cam.location = (R * math.sin(a), -R * math.cos(a), tgt.z + 2.0)
    cam.rotation_euler = (tgt - cam.location).to_track_quat("-Z", "Y").to_euler()
    sc.render.filepath = os.path.join(out, f"wire_{k:02d}.png")
    bpy.ops.render.render(write_still=True)
print("WROTE", out)
