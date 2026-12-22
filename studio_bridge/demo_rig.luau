--[[
    Builds the demo R6 rig (classic part sizes and Motor6D frames from
    bobeRS's own R6 definition) in Workspace, and enables HTTP requests for
    the bridge. Run it in Studio's command bar with this repository's Studio
    MCP (execute_luau, datamodel_type "Edit"), or paste it into the command
    bar. Replaces only the bobeRS_R6_Rig model it made earlier.
]]

local Workspace = game:GetService("Workspace")
local HttpService = game:GetService("HttpService")
HttpService.HttpEnabled = true

local old = Workspace:FindFirstChild("bobeRS_R6_Rig")
if old then
	old:Destroy()
end

local rig = Instance.new("Model")
rig.Name = "bobeRS_R6_Rig"

local function makePart(name, size, color, position)
	local part = Instance.new("Part")
	part.Name = name
	part.Size = size
	part.Color = color
	part.Anchored = false
	part.CanCollide = false
	part.TopSurface = Enum.SurfaceType.Smooth
	part.BottomSurface = Enum.SurfaceType.Smooth
	part.Position = position
	part.Parent = rig
	return part
end

local torsoPosition = Vector3.new(0, 3, 0)
local yellow = Color3.fromRGB(245, 205, 50)
local torso = makePart("Torso", Vector3.new(2, 2, 1), Color3.fromRGB(0, 100, 175), torsoPosition)
local head = makePart("Head", Vector3.new(2, 1, 1), yellow, torsoPosition + Vector3.new(0, 1.5, 0))
local leftArm = makePart("Left Arm", Vector3.new(1, 2, 1), yellow, torsoPosition + Vector3.new(-1.5, 0, 0))
local rightArm = makePart("Right Arm", Vector3.new(1, 2, 1), yellow, torsoPosition + Vector3.new(1.5, 0, 0))
local leftLeg = makePart("Left Leg", Vector3.new(1, 2, 1), Color3.fromRGB(75, 151, 75), torsoPosition + Vector3.new(-0.5, -2, 0))
local rightLeg = makePart("Right Leg", Vector3.new(1, 2, 1), Color3.fromRGB(75, 151, 75), torsoPosition + Vector3.new(0.5, -2, 0))
local root = makePart("HumanoidRootPart", Vector3.new(2, 2, 1), Color3.fromRGB(0, 100, 175), torsoPosition)
root.Anchored = true
root.Transparency = 1

local headMesh = Instance.new("SpecialMesh")
headMesh.MeshType = Enum.MeshType.Head
headMesh.Parent = head

local humanoid = Instance.new("Humanoid")
humanoid.Parent = rig

local FLIP = CFrame.new(0, 0, 0, -1, 0, 0, 0, 0, 1, 0, 1, 0)
local LEFT = CFrame.new(0, 0, 0, 0, 0, -1, 0, 1, 0, 1, 0, 0)
local RIGHT = CFrame.new(0, 0, 0, 0, 0, 1, 0, 1, 0, -1, 0, 0)

local function motor(name, part0, part1, c0, c1)
	local joint = Instance.new("Motor6D")
	joint.Name = name
	joint.Part0 = part0
	joint.Part1 = part1
	joint.C0 = c0
	joint.C1 = c1
	joint.Parent = torso
	return joint
end

motor("RootJoint", root, torso, CFrame.new(0, 0, 0) * FLIP, CFrame.new(0, 0, 0) * FLIP)
motor("Neck", torso, head, CFrame.new(0, 1, 0) * FLIP, CFrame.new(0, -0.5, 0) * FLIP)
motor("Left Shoulder", torso, leftArm, CFrame.new(-1, 0.5, 0) * LEFT, CFrame.new(0.5, 0.5, 0) * LEFT)
motor("Right Shoulder", torso, rightArm, CFrame.new(1, 0.5, 0) * RIGHT, CFrame.new(-0.5, 0.5, 0) * RIGHT)
motor("Left Hip", torso, leftLeg, CFrame.new(-1, -1, 0) * LEFT, CFrame.new(-0.5, 1, 0) * LEFT)
motor("Right Hip", torso, rightLeg, CFrame.new(1, -1, 0) * RIGHT, CFrame.new(0.5, 1, 0) * RIGHT)

rig.Parent = Workspace

return string.format(
	"%s | rigType=%s | http=%s",
	rig:GetFullName(),
	humanoid.RigType.Name,
	tostring(HttpService.HttpEnabled)
)
