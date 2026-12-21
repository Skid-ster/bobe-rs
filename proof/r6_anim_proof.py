"""Proof that bobeRS's KeyframeSequence JSON drives the R6 Blender bridge.

Loads the clip with the episode R6 importer (convert_r6_to_blender), builds
its armature + blocky body, bakes the action, runs the numeric pose test at
the shared key times and renders frames spread over the clip.

Run:
  blender.exe -b --python-exit-code 1 --python proof/r6_anim_proof.py -- \
      proof/r6_wave_walk_idle.json proof/r6_anim
"""

import os
import sys
from pathlib import Path

import bpy

ROOT = Path(__file__).resolve().parents[2]  # the repository root
R6_IMPORT = ROOT / "episode" / "roblox_bridge" / "blender" / "r6_import"
sys.path.insert(0, str(R6_IMPORT))

import convert_r6_to_blender as conv  # noqa: E402
import render_r6_proof as rrp  # noqa: E402

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
if len(argv) != 2:
    raise SystemExit("usage: blender -b --python r6_anim_proof.py -- <clip.json> <out dir>")
clip_path, out_dir = os.path.abspath(argv[0]), os.path.abspath(argv[1])
os.makedirs(out_dir, exist_ok=True)

plan = conv.load_plan(clip_path)
print(f"PLAN_OK name={plan['name']} bones={len(plan['bones'])} frames={len(plan['frames'])} "
      f"fps={plan['fps']} end={plan['endFrame']} partScale={plan['partScale']}")

# The full-proof module is driven with our plan instead of the Studio clip.
rrp.PLAN = plan
rrp.PART_TO_BONE = {b["part"]: b["name"] for b in plan["bones"]}
rrp.PROOF = Path(out_dir)

rrp.clear_scene()
arm = rrp.build_armature(plan)
rrp.apply_action(arm, plan)
objs = rrp.build_body(arm, plan)
rrp.setup_camera_and_lights()
rrp.setup_render()

scene = bpy.context.scene
# Smaller than the 720x1280 full proof: this is a quick visual check.
scene.render.resolution_x = 360
scene.render.resolution_y = 640
if hasattr(scene, "eevee"):
    for attr in ("taa_render_samples", "taa_samples"):
        if hasattr(scene.eevee, attr):
            setattr(scene.eevee, attr, 16)

# The numeric test: Blender's bone basis euler against the JSON eulerDeg at
# the same times the Studio-clip proof checks.
result = rrp.numeric_test(arm, objs, plan)
if result["worst_euler_delta_deg"] > 0.01:
    raise SystemExit(f"euler delta too big: {result['worst_euler_delta_deg']}")
if result["worst_mesh_center_delta_m"] > 0.001:
    raise SystemExit(f"mesh centre delta too big: {result['worst_mesh_center_delta_m']}")

# Idle, wave (up / tilt / down), walk (both phases), idle end.
frames = [0, 21, 27, 60, 66, 72, 84, 96]
for f in frames:
    scene.frame_set(f)
    scene.render.filepath = os.path.join(out_dir, f"f{f:03d}.png")
    bpy.ops.render.render(write_still=True)
    print("rendered", scene.render.filepath)
print("DONE")
