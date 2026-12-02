"""Blockout of the neon alley for perspective-true layout: flat grey shading + Freestyle edges, eye-level camera.
blender -b --python alley.py -- <out dir>
Units: metres. Alley along +Y, 2.6 m wide, walls 9 m tall, 30 m long; camera at eye level 1.55 m, near the left wall
side, looking down the alley. Signs on the left wall (A big BAR board near, B square mid, C small arrow far), a door
and an AC unit on the right wall near the camera, windows high on the right, a bin by the door."""
import bpy, sys, math, mathutils, os
out = sys.argv[sys.argv.index("--") + 1]
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
def box(name, loc, size, mat):
    bpy.ops.mesh.primitive_cube_add(location=loc)
    o = bpy.context.active_object; o.name = name; o.scale = (size[0] / 2, size[1] / 2, size[2] / 2)
    o.data.materials.append(mat); return o
def mat(name, v):
    m = bpy.data.materials.new(name); m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]; b.inputs["Base Color"].default_value = (v, v, v, 1); b.inputs["Roughness"].default_value = 1
    return m
wall, floor, dark, board, prop = mat("wall", 0.55), mat("floor", 0.35), mat("dark", 0.08), mat("board", 0.15), mat("prop", 0.7)
W, L, H = 3.6, 30.0, 9.0
box("wallL", (-W / 2 - 0.15, L / 2, H / 2), (0.3, L, H), wall)
box("wallR", (W / 2 + 0.15, L / 2, H / 2), (0.3, L, H), wall)
box("floor", (0, L / 2, -0.05), (W, L, 0.1), floor)
box("end", (0, L + 0.15, H / 2), (W + 0.6, 0.3, H), wall)
box("step", (W / 2 - 0.25, 5.4, 0.08), (0.5, 1.2, 0.16), prop)
box("door", (W / 2 - 0.01, 5.4, 1.05), (0.04, 0.95, 2.1), dark)
box("ac", (W / 2 - 0.3, 6.6, 3.1), (0.6, 0.85, 0.6), prop)
box("bin", (W / 2 - 0.35, 7.3, 0.45), (0.5, 0.5, 0.9), prop)
for i, (y, z) in enumerate([(4.5, 6.2), (8.0, 5.0), (8.9, 5.0), (13.0, 6.5)]):
    box(f"win{i}", (W / 2 - 0.01, y, z), (0.03, 0.7, 1.0), dark)
# signs: boards perpendicular to the left wall (blade signs), so they read in perspective
box("signA", (-W / 2 + 0.55, 4.6, 3.6), (0.9, 0.08, 2.0), board)    # BAR, blade sign facing down the alley, near
box("signB", (-W / 2 + 0.4, 9.5, 3.0), (0.7, 0.06, 0.7), board)    # glass, middle
box("signC", (-W / 2 + 0.45, 15.0, 2.8), (0.9, 0.05, 0.3), board)    # arrow, far
for k, y in enumerate((4.6, 9.5, 15.0)):
    box(f"bracket{k}", (-W / 2 + 0.05, y, (3.4, 3.0, 2.9)[k] + 0.2), (0.1, 0.05, 0.05), dark)
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); sc.collection.objects.link(cam); sc.camera = cam
cam.data.lens = 24; cam.data.sensor_width = 36
cam.location = (0.7, 0.6, 1.55)
tgt = mathutils.Vector((-0.2, 20.0, 2.6)); cam.rotation_euler = (tgt - cam.location).to_track_quat("-Z", "Y").to_euler()
sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN")); sc.collection.objects.link(sun)
sun.data.energy = 3; sun.rotation_euler = (math.radians(55), math.radians(-20), math.radians(30))
w = bpy.data.worlds.new("w"); sc.world = w; w.color = (0.05, 0.06, 0.1)
sc.render.engine = "BLENDER_EEVEE" if "BLENDER_EEVEE" in [e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items] else "BLENDER_EEVEE_NEXT"
sc.render.resolution_x, sc.render.resolution_y = 1536, 1024
sc.view_settings.view_transform = "Standard"
sc.render.use_freestyle = True; sc.render.line_thickness_mode = "ABSOLUTE"; sc.render.line_thickness = 1.5
vl = sc.view_layers[0]; ls = vl.freestyle_settings.linesets[0] if vl.freestyle_settings.linesets else vl.freestyle_settings.linesets.new("ink")
if ls.linestyle is None:
    ls.linestyle = bpy.data.linestyles.new("ink")
ls.linestyle.color = (0, 0, 0); ls.select_by_visibility = True
sc.render.filepath = os.path.join(out, "layout.png"); bpy.ops.render.render(write_still=True)
# camera + vanishing point for the perspective check
import json
proj = lambda p: tuple(float(v) for v in __import__("bpy_extras.object_utils", fromlist=["x"]).world_to_camera_view(sc, cam, mathutils.Vector(p)))
json.dump({"vp_far": proj((0.0, 1e4, 1.55)), "lens_mm": cam.data.lens}, open(os.path.join(out, "layout.json"), "w"))
print("WROTE")
