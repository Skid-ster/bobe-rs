"""Proof that bobeRS's GLB loads in Blender: import, check, light, render.

Run headless:
  blender.exe -b --python-exit-code 1 --python proof/render_proof.py -- \
      examples/base.glb proof/base_render.png
"""

import math
import os
import sys

import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
if len(argv) != 2:
    raise SystemExit("usage: blender -b --python render_proof.py -- <in.glb> <out.png>")
glb_path, out_path = (os.path.abspath(p) for p in argv)

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=glb_path)

scene = bpy.context.scene
meshes = [o for o in scene.objects if o.type == "MESH"]
if not meshes:
    raise SystemExit(f"no meshes imported from {glb_path}")
total_vertices = sum(len(o.data.vertices) for o in meshes)
total_polygons = sum(len(o.data.polygons) for o in meshes)
print(f"IMPORT_OK objects={len(meshes)} vertices={total_vertices} polygons={total_polygons}")
for o in meshes:
    materials = [m.name for m in o.data.materials]
    print(f"  object={o.name!r} verts={len(o.data.vertices)} materials={materials}")

# World-space bounds of everything imported.
points = [o.matrix_world @ Vector(corner) for o in meshes for corner in o.bound_box]
min_v = Vector((min(p.x for p in points), min(p.y for p in points), min(p.z for p in points)))
max_v = Vector((max(p.x for p in points), max(p.y for p in points), max(p.z for p in points)))
center = (min_v + max_v) / 2
size = (max_v - min_v).length
print(f"BOUNDS min={tuple(round(v, 3) for v in min_v)} max={tuple(round(v, 3) for v in max_v)} size={size:.3f}")

# Ground plane just under the model.
ground_mesh = bpy.data.meshes.new("ground")
extent = size * 4
ground_mesh.from_pydata(
    [(-extent, -extent, 0), (extent, -extent, 0), (extent, extent, 0), (-extent, extent, 0)],
    [],
    [(0, 1, 2, 3)],
)
ground = bpy.data.objects.new("ground", ground_mesh)
ground.location = (center.x, center.y, min_v.z - 0.002)
scene.collection.objects.link(ground)
ground_material = bpy.data.materials.new("ground")
ground_material.use_nodes = True
bsdf = ground_material.node_tree.nodes.get("Principled BSDF")
if bsdf is not None:
    bsdf.inputs["Base Color"].default_value = (0.82, 0.81, 0.79, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.85
ground.data.materials.append(ground_material)

# Camera framed on the bounds.
camera_data = bpy.data.cameras.new("camera")
camera_data.lens = 50
camera = bpy.data.objects.new("camera", camera_data)
scene.collection.objects.link(camera)
view_dir = Vector((1.8, -2.4, 1.4)).normalized()
camera.location = center + view_dir * size * 1.9
look = (center - camera.location).normalized()
camera.rotation_euler = look.to_track_quat("-Z", "Y").to_euler()
scene.camera = camera

# Key sun plus a soft area fill.
sun_data = bpy.data.lights.new("sun", "SUN")
sun_data.energy = 3.5
sun_data.angle = math.radians(12)
sun = bpy.data.objects.new("sun", sun_data)
scene.collection.objects.link(sun)
sun.rotation_euler = (math.radians(52), 0.0, math.radians(35))

fill_data = bpy.data.lights.new("fill", "AREA")
fill_data.energy = 150 * size * size
fill_data.size = size * 1.5
fill = bpy.data.objects.new("fill", fill_data)
scene.collection.objects.link(fill)
fill.location = center + Vector((-1.5, -2.0, 2.2)) * size
fill.rotation_euler = (center - fill.location).normalized().to_track_quat("-Z", "Y").to_euler()

world = bpy.data.worlds.new("world")
world.use_nodes = True
background = world.node_tree.nodes.get("Background")
if background is not None:
    background.inputs[0].default_value = (0.88, 0.91, 0.95, 1.0)
    background.inputs[1].default_value = 0.8
scene.world = world

# Render settings: prefer EEVEE, fall back to Cycles, then Workbench.
engines = [e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items]
eevee = next((e for e in engines if "EEVEE" in e), None)
cycle = "CYCLES" if "CYCLES" in engines else None
engine = eevee or cycle or "BLENDER_WORKBENCH"
scene.render.engine = engine
print(f"ENGINE {engine} (available: {engines})")
if engine == "CYCLES":
    scene.cycles.samples = 32
    scene.cycles.use_denoising = True
elif "EEVEE" in engine and hasattr(scene, "eevee"):
    for attr, value in (("taa_render_samples", 32),):
        if hasattr(scene.eevee, attr):
            setattr(scene.eevee, attr, value)

scene.render.resolution_x = 720
scene.render.resolution_y = 720
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGB"
scene.render.filepath = out_path
os.makedirs(os.path.dirname(out_path), exist_ok=True)

bpy.ops.render.render(write_still=True)
if not os.path.exists(out_path):
    raise SystemExit(f"render did not write {out_path}")
print(f"RENDER_OK {out_path} bytes={os.path.getsize(out_path)}")
