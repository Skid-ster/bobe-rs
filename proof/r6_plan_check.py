import sys

sys.path.insert(0, r"C:\Users\jayzachar\Documents\Default Project\episode\roblox_bridge\blender\r6_import")
from convert_r6_to_blender import load_plan

plan = load_plan(sys.argv[1])
print("bones", len(plan["bones"]), "frames", len(plan["frames"]), "end", plan["endFrame"])
print("parts", [p["name"] for p in plan["parts"]])
print("bones:", ", ".join(f"{b['name']}<-{b['parent']}" for b in plan["bones"]))
frame = plan["frames"][15]
print("t=0.5 right arm euler", [round(v, 3) for v in frame["poses"]["Right Arm"]["roblox_euler_deg"]])
print("t=0.5 left arm euler", [round(v, 3) for v in frame["poses"]["Left Arm"]["roblox_euler_deg"]])
