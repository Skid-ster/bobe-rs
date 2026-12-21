"""Proof for the mesh operators + group hierarchy: import the GLB, verify the
node hierarchy (names, parents, shared meshes), then light and render it.

Run headless:
  blender.exe -b --python-exit-code 1 --python proof/ops_proof.py -- \
      examples/ops.glb proof/ops_render.png
"""

import math
import os
import sys

import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
if len(argv) != 2:
    raise SystemExit("usage: blender -b --python ops_proof.py -- <in.glb> <out.png>")
glb_path, out_path = (os.path.abspath(p) for p in argv)

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=glb_path)

scene = bpy.context.scene
meshes = [o for o in scene.objects if o.type == "MESH"]
if not meshes:
    raise SystemExit(f"no meshes imported from {glb_path}")
print(f"IMPORT_OK meshes={len(meshes)} empties={sum(1 for o in scene.objects if o.type == 'EMPTY')}")

# The hierarchy as Blender sees it: name, type and parent for every object.
for o in sorted(scene.objects, key=lambda o: o.name):
    print(f"  object={o.name!r} type={o.type} parent={o.parent.name if o.parent else None!r}")

def ancestors(o):
    chain = []
    while o.parent is not None:
        o = o.parent
        chain.append(o.name)
    return chain

def find(kind, prefix):
    hits = [o for o in scene.objects if o.type == kind and o.name.startswith(prefix)]
    if not hits:
        raise SystemExit(f"no {kind} named {prefix}* in the import")
    return hits

# The group nodes become empties: arm at the root, hand under it.
arm = find("EMPTY", "arm")[0]
hand = find("EMPTY", "hand")[0]
if arm.name not in ancestors(hand):
    raise SystemExit(f"hand group {hand.name!r} is not under arm {arm.name!r}: {ancestors(hand)}")
print(f"HIERARCHY_OK arm={arm.name!r} -> hand={hand.name!r}")

# The arm and hand meshes hang off their group nodes.
for part in ("arm", "hand"):
    mesh = next(o for o in meshes if o.name.startswith(part))
    if part not in " ".join(ancestors(mesh)) and mesh.parent is None:
        raise SystemExit(f"mesh {mesh.name!r} has no group parent")
    print(f"  part={mesh.name!r} ancestors={ancestors(mesh)}")

# The three inst pegs share one mesh datablock.
pegs = [o for o in meshes if o.name.startswith("peg")]
if len(pegs) != 3:
    raise SystemExit(f"expected 3 peg meshes, got {[o.name for o in pegs]}")
shared = {o.data.name for o in pegs}
if len(shared) != 1:
    raise SystemExit(f"peg copies do not share mesh data: {shared}")
print(f"SHARED_MESH_OK pegs={[o.name for o in pegs]} data={shared.pop()}")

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
camera.location = center + view_dir * size * 1.6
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
print(f"ENGINE {engine}")
if engine == "CYCLES":
    scene.cycles.samples = 32
    scene.cycles.use_denoising = True
elif "EEVEE" in engine and hasattr(scene, "eevee"):
    for attr, value in (("taa_render_samples", 32),):
        if hasattr(scene.eevee, attr):
            setattr(scene.eevee, attr, value)

scene.render.resolution_x = 900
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
