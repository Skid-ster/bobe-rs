"""Proof for the R6/R15 rig export: import the rig GLB, verify the skinned
armature (joint bones, their hierarchy and pivots, body parts skinned to it),
then light and render it.

Run headless:
  blender.exe -b --python-exit-code 1 --python proof/r6_rig_proof.py -- \
      proof/r6_rig.glb proof/r6_rig_render.png
"""

import math
import os
import sys

import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
if len(argv) != 2:
    raise SystemExit("usage: blender -b --python r6_rig_proof.py -- <in.glb> <out.png>")
glb_path, out_path = (os.path.abspath(p) for p in argv)

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=glb_path)

scene = bpy.context.scene
# The glTF importer puts its bone-display icosphere in glTF_not_exported.
meshes = [
    o for o in scene.objects
    if o.type == "MESH" and not any(c.name == "glTF_not_exported" for c in o.users_collection)
]
armatures = [o for o in scene.objects if o.type == "ARMATURE"]
if not meshes:
    raise SystemExit(f"no meshes imported from {glb_path}")
if len(armatures) != 1:
    raise SystemExit(f"expected one armature, got {[o.name for o in armatures]}")
armature = armatures[0]
bones = armature.data.bones
print(f"IMPORT_OK meshes={len(meshes)} armature={armature.name!r} bones={len(bones)}")

# The joint tree is real bone parentage now.
joints = {
    "HumanoidRootPart": None,
    "Torso": "HumanoidRootPart",
    "Head": "Torso",
    "Left Arm": "Torso",
    "Right Arm": "Torso",
    "Left Leg": "Torso",
    "Right Leg": "Torso",
}
for name, parent in joints.items():
    bone = bones.get(name)
    if bone is None:
        raise SystemExit(f"no joint bone named {name!r}: {[b.name for b in bones]}")
    got = bone.parent.name if bone.parent else None
    if got != parent:
        raise SystemExit(f"{name!r}: bone parent {got!r} != {parent!r}")
    print(f"  joint={bone.name!r} parent={got!r}")

# The pivot of each joint in the imported (Blender Z-up, metres) space.
expected = {
    "HumanoidRootPart": (0.0, 0.0, 0.0),
    "Torso": (0.0, 0.0, 0.0),
    "Head": (0.0, 0.0, 0.5),
    "Left Arm": (-0.5, 0.0, 0.25),
    "Right Arm": (0.5, 0.0, 0.25),
    "Left Leg": (-0.5, 0.0, -0.5),
    "Right Leg": (0.5, 0.0, -0.5),
}
for name, want in expected.items():
    got = bones[name].head_local
    if (got - Vector(want)).length > 1e-5:
        raise SystemExit(f"{name}: pivot {tuple(got)} != {want}")
print("PIVOTS_OK")

# Each body part is a skinned mesh: parented to the armature, deformed by an
# armature modifier, and weighted to its joint's vertex group.
for part in ("Torso", "Head", "Left Arm", "Right Arm", "Left Leg", "Right Leg"):
    mesh = next(o for o in meshes if o.name.startswith(part))
    if mesh.parent != armature:
        raise SystemExit(f"mesh {mesh.name!r} parent {mesh.parent!r} != armature")
    modifiers = [m for m in mesh.modifiers if m.type == "ARMATURE"]
    if not modifiers or modifiers[0].object != armature:
        raise SystemExit(f"mesh {mesh.name!r} is not deformed by the armature")
    groups = [g.name for g in mesh.vertex_groups]
    if part not in groups:
        raise SystemExit(f"mesh {mesh.name!r} has no {part!r} vertex group: {groups}")
    print(f"  part={mesh.name!r} skinned=armature groups={len(groups)}")
print("SKIN_OK")

# Smooth weights: every vertex's weights sum to 1, and the seam rings blend
# two joints instead of following one rigidly.
def weights_of(mesh):
    return [
        {mesh.vertex_groups[g.group].name: g.weight for g in v.groups if g.weight > 1e-6}
        for v in mesh.data.vertices
    ]

blended = {}
for part in ("Torso", "Head", "Left Arm", "Right Arm", "Left Leg", "Right Leg"):
    mesh = next(o for o in meshes if o.name.startswith(part))
    for i, row in enumerate(weights_of(mesh)):
        total = sum(row.values())
        if abs(total - 1.0) > 1e-4:
            raise SystemExit(f"{mesh.name}[{i}]: weights sum to {total}")
        if len(row) > 1:
            blended[part] = blended.get(part, 0) + 1
if blended.get("Head", 0) < 4:
    raise SystemExit(f"the neck seam does not blend: {blended}")
print(f"WEIGHTS_OK blended={blended}")

# Deformation: pose the neck and check the head's bottom ring stays on the
# torso's top ring (a rigid skin would separate them by the whole rotation).
import math

head_mesh = next(o for o in meshes if o.name.startswith("Head"))
torso_mesh = next(o for o in meshes if o.name.startswith("Torso"))

def world_verts(obj, depsgraph):
    evaluated = obj.evaluated_get(depsgraph)
    data = evaluated.to_mesh()
    try:
        return [evaluated.matrix_world @ v.co for v in data.vertices]
    finally:
        evaluated.to_mesh_clear()

rest_depsgraph = bpy.context.evaluated_depsgraph_get()
rest_head = world_verts(head_mesh, rest_depsgraph)
rest_torso = world_verts(torso_mesh, rest_depsgraph)
head_bottom = min(v.z for v in rest_head)
torso_top = max(v.z for v in rest_torso)
head_ring = [i for i, v in enumerate(rest_head) if v.z < head_bottom + 1e-5]
torso_ring = [i for i, v in enumerate(rest_torso) if v.z > torso_top - 1e-5]
if len(head_ring) < 4 or len(torso_ring) < 4:
    raise SystemExit(f"seam rings too small: {len(head_ring)} head, {len(torso_ring)} torso")

neck = armature.pose.bones["Head"]
neck.rotation_mode = "XYZ"
neck.rotation_euler = (0.0, 0.0, math.radians(50))
bpy.context.view_layer.update()
posed_depsgraph = bpy.context.evaluated_depsgraph_get()
posed_head = world_verts(head_mesh, posed_depsgraph)
posed_torso = world_verts(torso_mesh, posed_depsgraph)

def ring_gap(head_points, torso_points):
    return max(min((h - t).length for t in torso_points) for h in head_points)

gap_smooth = ring_gap([posed_head[i] for i in head_ring], [posed_torso[i] for i in torso_ring])
# What a rigid head would do: the neck bone's deform matrix on the same ring.
bone = armature.data.bones["Head"]
rigid = armature.matrix_world @ neck.matrix @ bone.matrix_local.inverted() @ armature.matrix_world.inverted()
gap_rigid = ring_gap([rigid @ rest_head[i] for i in head_ring], [rest_torso[i] for i in torso_ring])
print(f"DEFORM_OK smooth_gap={gap_smooth:.6f} rigid_gap={gap_rigid:.6f}")
if gap_smooth > 1e-4:
    raise SystemExit(f"the blended seam separated by {gap_smooth}")
if gap_rigid < 0.05:
    raise SystemExit(f"the rigid comparison is too small to prove anything: {gap_rigid}")

# Keep a visible pose for the render: the neck turned, the left arm raised.
left = armature.pose.bones["Left Arm"]
left.rotation_mode = "XYZ"
left.rotation_euler = (math.radians(-60), 0.0, 0.0)
bpy.context.view_layer.update()

# World-space bounds of everything imported.
points = [o.matrix_world @ Vector(corner) for o in meshes for corner in o.bound_box]
min_v = Vector((min(p.x for p in points), min(p.y for p in points), min(p.z for p in points)))
max_v = Vector((max(p.x for p in points), max(p.y for p in points), max(p.z for p in points)))
center = (min_v + max_v) / 2
size = (max_v - min_v).length
print(f"BOUNDS min={tuple(round(v, 3) for v in min_v)} max={tuple(round(v, 3) for v in max_v)} size={size:.3f}")

# Ground plane under the feet.
ground_mesh = bpy.data.meshes.new("ground")
extent = size * 3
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
view_dir = Vector((1.6, -2.2, 1.0)).normalized()
camera.location = center + view_dir * size * 1.5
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
fill_data.energy = 120 * size * size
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
