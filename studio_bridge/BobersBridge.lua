--[[
    BobersBridge: the Studio half of the bobeRS animation bridge.

    It polls the local mailbox that `bobers-mcp` serves (GET /clip), rebuilds
    the clip as a KeyframeSequence, registers it with KeyframeSequenceProvider,
    loads the result as an Animation and plays it on the selected R6/R15 rig.
    Each result is reported back (POST /ack) and written to
    ServerStorage.BobersBridge for inspection.

    bobers-mcp publishes a clip baked into dense keyframes (its curves sampled
    at a fixed fps), so CurveAnimation curves play through the KeyframeSequence
    like any other pose. Face tracks have no KeyframeSequence representation,
    so they are driven here instead: a FaceControls instance under the rig's
    Head gets the sampled values every frame. That deforms a dynamic head; a
    blocky R6/R15 head has no facial rig, so there the values are set but
    nothing visibly moves.

    Edit-mode preview: Studio's Animator does not evaluate AnimationTracks in
    edit mode (verified: weight 0, time frozen), so the plugin also poses the
    rig itself by driving each Motor6D's C0 (Motor6D.Transform is not applied
    in edit mode, C0 is) from the same sampled clip. The preview pauses during
    Run/Play, where the Animator takes over, and the Stop button restores every
    motor it touched (a preview left behind by a plugin reload is restored from
    the bobeRS_PreviewC0 attributes on the next load).

    This file is the source of truth; install steps are in studio_bridge/README.md.
    It is a single Script, so it can be saved as a `.lua` plugin as is.
]]

local HttpService = game:GetService("HttpService")
local KeyframeSequenceProvider = game:GetService("KeyframeSequenceProvider")
local RunService = game:GetService("RunService")
local Selection = game:GetService("Selection")
local ServerStorage = game:GetService("ServerStorage")
local Workspace = game:GetService("Workspace")

-- `localhost`, not `127.0.0.1`: Studio's HttpService refuses requests to
-- literal private/reserved IP addresses ("Request to private/reserved IP
-- addresses is not allowed"), but accepts the localhost name.
local BRIDGE_URL = plugin:GetSetting("bridgeUrl") or "http://localhost:7878"
local POLL_SECONDS = 0.5
local SAMPLE_FPS = 30

local toolbar = plugin:CreateToolbar("bobeRS")
local autoButton = toolbar:CreateButton(
	"BobersBridgeAuto",
	"Poll the bobeRS mailbox and play each new clip",
	"",
	"Auto play"
)
autoButton.ClickableWhenViewportHidden = true
local playButton = toolbar:CreateButton(
	"BobersBridgePlay",
	"Play the latest clip now",
	"",
	"Play latest"
)
playButton.ClickableWhenViewportHidden = true
local stopButton = toolbar:CreateButton(
	"BobersBridgeStop",
	"Stop the clip this plugin is playing",
	"",
	"Stop"
)
stopButton.ClickableWhenViewportHidden = true

local auto = true
-- Freshness token: a clip plays only when it was published after the last one
-- this plugin played. Starting at load time means a plugin reload does not
-- replay an old clip, while a clip sent during the reload still plays.
local lastPlayedAt = DateTime.now().UnixTimestampMillis
local currentTrack = nil
local lastError = nil

-- The face driver: FaceControls values follow the clip's face tracks while a
-- clip plays. Generation tokens stop the old loop when a new clip replaces it.
local face = { generation = 0, controls = nil, created = false, saved = {} }

-- The edit-mode preview: Motor6D C0s follow the sampled clip while the
-- Animator cannot run. `rest` holds each motor's C0 before the preview.
local preview = {
	active = false,
	posed = false,
	generation = 0,
	motors = {},
	rest = {},
}

-- The plugin can load before any place is open (Studio startup), where the
-- DataModel refuses writes: status writes must never kill the poll loop.
local function statusFolder()
	local ok, folder = pcall(function()
		local existing = ServerStorage:FindFirstChild("BobersBridge")
		if existing then
			return existing
		end
		local created = Instance.new("Folder")
		created.Name = "BobersBridge"
		created.Parent = ServerStorage
		return created
	end)
	return ok and folder or nil
end

local function setStatus(key, value)
	local folder = statusFolder()
	if not folder then
		return
	end
	local item = folder:FindFirstChild(key)
	if not item then
		item = Instance.new("StringValue")
		item.Name = key
		item.Parent = folder
	end
	item.Value = tostring(value)
end

local function noteError(message)
	if message ~= lastError then
		lastError = message
		warn("[bobeRS bridge] " .. message)
	end
	setStatus("LastError", message)
end

local function enumOf(enum, name)
	if not name then
		return nil
	end
	local ok, value = pcall(function()
		return enum[name]
	end)
	return ok and value or nil
end

-- ---------------------------------------------------------------------------
-- Sampling: the clip's value at any time
-- ---------------------------------------------------------------------------

-- The clip schema: cframe = [pos xyz, right xyz, up xyz, look xyz], where
-- `look` is Roblox's LookVector, i.e. the negated third column of the CFrame
-- (identity is [1,0,0, 0,1,0, 0,0,-1]). CFrame.new takes the columns, so the
-- look vector is negated here.
local function poseCFrame(entry)
	local c = entry.cframe
	if type(c) == "table" and #c >= 12 then
		return CFrame.new(
			c[1], c[2], c[3],
			c[4], c[7], -c[10],
			c[5], c[8], -c[11],
			c[6], c[9], -c[12]
		)
	end
	local p = entry.position or { 0, 0, 0 }
	local e = entry.eulerDeg or { 0, 0, 0 }
	return CFrame.new(p[1], p[2], p[3])
		* CFrame.Angles(math.rad(e[1]), math.rad(e[2]), math.rad(e[3]))
end

local function findPose(node, part)
	if node.name == part then
		return node
	end
	for _, child in node.children or {} do
		local found = findPose(child, part)
		if found then
			return found
		end
	end
	return nil
end

-- One keyframe's pose for a part, or the identity.
local function frameOf(key, part)
	local poses = key.poses
	local node = poses and poses[1] and findPose(poses[1], part)
	return node and poseCFrame(node) or CFrame.new()
end

-- The keyframed pose (pose keys only, slerped between keys) at t.
local function poseAtKeys(doc, part, t)
	local keys = doc.keyframes or {}
	if #keys == 0 then
		return CFrame.new()
	end
	if t <= keys[1].time then
		return frameOf(keys[1], part)
	end
	for i = 2, #keys do
		if t <= keys[i].time then
			local a, b = keys[i - 1], keys[i]
			local span = b.time - a.time
			local alpha = span > 0 and (t - a.time) / span or 1
			return frameOf(a, part):Lerp(frameOf(b, part), alpha)
		end
	end
	return frameOf(keys[#keys], part)
end

-- A quaternion (xyzw) as a rotation CFrame.
local function quatCFrame(value)
	local x, y, z, w = value[1] or 0, value[2] or 0, value[3] or 0, value[4] or 1
	return CFrame.new(0, 0, 0,
		1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
		2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
		2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)
	)
end

-- The keys around t: (a, b, alpha) with a == b when clamped.
local function keyAt(curve, t)
	local keys = curve.keys
	if not keys or #keys == 0 then
		return nil
	end
	if t <= keys[1].time then
		return keys[1], keys[1], 0
	end
	for i = 2, #keys do
		local a, b = keys[i - 1], keys[i]
		if t <= b.time then
			local span = b.time - a.time
			return a, b, span > 0 and (t - a.time) / span or 1
		end
	end
	local last = keys[#keys]
	return last, last, 0
end

-- A rotation curve at t as a CFrame (the quaternion keys slerped).
local function curveCFrame(curve, t)
	local a, b, alpha = keyAt(curve, t)
	if not a then
		return nil
	end
	return quatCFrame(a.value):Lerp(quatCFrame(b.value), alpha)
end

-- A non-rotation curve (vector or float) at t; a float returns one number.
local function curveValue(curve, t)
	local a, b, alpha = keyAt(curve, t)
	if not a then
		return nil
	end
	if #a.value == 1 and #b.value == 1 then
		return a.value[1] + (b.value[1] - a.value[1]) * alpha
	end
	local out = {}
	for i = 1, math.min(#a.value, #b.value) do
		out[i] = a.value[i] + (b.value[i] - a.value[i]) * alpha
	end
	return out
end

-- The full pose of a part at t: pose keys, overridden by its curves.
local function poseAt(doc, part, t)
	local frame = poseAtKeys(doc, part, t)
	local position = frame.Position
	local rotation = frame.Rotation
	for _, curve in doc.curveAnimation and doc.curveAnimation.curves or {} do
		if curve.name == part then
			if curve.type == "RotationCurve" then
				rotation = curveCFrame(curve, t) or rotation
			elseif curve.type == "VectorCurve" then
				local value = curveValue(curve, t)
				if value then
					position = Vector3.new(value[1] or 0, value[2] or 0, value[3] or 0)
				end
			end
		end
	end
	return CFrame.new(position) * rotation
end

-- The clip's time span: the last time any channel has a value.
local function clipLength(doc)
	local length = 0
	for _, key in doc.keyframes or {} do
		length = math.max(length, key.time or 0)
	end
	for _, curve in doc.curveAnimation and doc.curveAnimation.curves or {} do
		for _, key in curve.keys or {} do
			length = math.max(length, key.time or 0)
		end
	end
	for _, track in doc.faceTracks or {} do
		for _, key in track.keys or {} do
			length = math.max(length, key.time or 0)
		end
	end
	return length
end

-- The clip's time at a wall-clock offset: looped clips wrap, others clamp.
local function clipTime(doc, elapsed, length)
	if length <= 0 then
		return 0
	end
	if doc.loop then
		return elapsed % length
	end
	return math.min(elapsed, length)
end

-- Sort the key tables so a hand-sent clip samples correctly too.
local function normalize(doc)
	local byTime = function(a, b)
		return (a.time or 0) < (b.time or 0)
	end
	if doc.keyframes then
		table.sort(doc.keyframes, byTime)
	end
	for _, curve in doc.curveAnimation and doc.curveAnimation.curves or {} do
		if curve.keys then
			table.sort(curve.keys, byTime)
		end
	end
	for _, track in doc.faceTracks or {} do
		if track.keys then
			table.sort(track.keys, byTime)
		end
	end
end

-- ---------------------------------------------------------------------------
-- Face tracks: FaceControls driving (Roblox animations cannot key faces)
-- ---------------------------------------------------------------------------

local function faceControlsFor(rig)
	local head = rig:FindFirstChild("Head")
	if not head then
		return nil
	end
	local existing = head:FindFirstChildOfClass("FaceControls")
	if existing then
		face.created = false
		return existing
	end
	local ok, created = pcall(function()
		local controls = Instance.new("FaceControls")
		controls.Name = "bobeRS_FaceControls"
		controls.Parent = head
		return controls
	end)
	if not ok then
		return nil
	end
	face.created = true
	return created
end

-- Set every tracked control at t; returns how many were driven.
local function applyFaceAt(doc, controls, t)
	local driven = 0
	for _, track in doc.faceTracks or {} do
		local value = curveValue(track, t)
		if value then
			local ok = pcall(function()
				controls[track.name] = math.clamp(value, 0, 1)
			end)
			if ok then
				driven += 1
			end
		end
	end
	return driven
end

local function stopFace()
	face.generation += 1
	if face.controls then
		for name, value in face.saved do
			pcall(function()
				face.controls[name] = value
			end)
		end
		if face.created and face.controls.Parent then
			face.controls:Destroy()
		end
	end
	face.controls = nil
	face.saved = {}
	setStatus("FaceDriven", 0)
end

-- Follow the clip's face tracks on the rig's Head while it plays.
local function driveFace(doc, rig)
	stopFace()
	if not doc.faceTracks or #doc.faceTracks == 0 then
		setStatus("FaceControls", "none")
		return
	end
	local controls = faceControlsFor(rig)
	if not controls then
		setStatus("FaceControls", "unavailable")
		return
	end
	face.controls = controls
	for _, track in doc.faceTracks do
		local ok, value = pcall(function()
			return controls[track.name]
		end)
		if ok then
			face.saved[track.name] = value
		end
	end
	face.generation += 1
	local generation = face.generation
	local started = os.clock()
	local length = clipLength(doc)
	setStatus("FaceControls", (face.created and "created " or "reused ") .. #doc.faceTracks .. " tracks")
	task.spawn(function()
		while face.generation == generation and face.controls and face.controls.Parent do
			local t = clipTime(doc, os.clock() - started, length)
			setStatus("FaceDriven", applyFaceAt(doc, face.controls, t))
			task.wait(1 / SAMPLE_FPS)
		end
	end)
end

-- ---------------------------------------------------------------------------
-- Edit-mode preview: pose the rig's Motor6Ds directly
-- ---------------------------------------------------------------------------

local function motorsOf(rig)
	local motors = {}
	for _, descendant in rig:GetDescendants() do
		if descendant:IsA("Motor6D") then
			table.insert(motors, descendant)
		end
	end
	return motors
end

-- tostring(CFrame) is "x, y, z, r00, r01, ...", 12 numbers.
local function parseCFrame(text)
	local numbers = {}
	for piece in string.gmatch(text, "[^,]+") do
		local number = tonumber(piece)
		if number then
			table.insert(numbers, number)
		end
	end
	if #numbers < 12 then
		return nil
	end
	return CFrame.new(
		numbers[1], numbers[2], numbers[3],
		numbers[4], numbers[5], numbers[6],
		numbers[7], numbers[8], numbers[9],
		numbers[10], numbers[11], numbers[12]
	)
end

-- The motor's C0 before this plugin posed it: a preview left behind by a
-- crashed or reloaded plugin session is recovered from its attribute.
local function restC0(motor)
	local stored = motor:GetAttribute("bobeRS_PreviewC0")
	return (stored and parseCFrame(stored)) or motor.C0
end

local function stopPreview()
	if not preview.active then
		return
	end
	preview.active = false
	preview.generation += 1
	for motor, rest in preview.rest do
		if motor.Parent then
			motor.C0 = rest
			motor:SetAttribute("bobeRS_PreviewC0", nil)
		end
	end
	preview.motors = {}
	preview.rest = {}
	preview.posed = false
	setStatus("Previewing", false)
end

local function startPreview(doc, rig)
	stopPreview()
	local motors = motorsOf(rig)
	if #motors == 0 then
		setStatus("Previewing", "no motors")
		return
	end
	preview.active = true
	preview.posed = true
	preview.generation += 1
	local generation = preview.generation
	preview.motors = motors
	for _, motor in motors do
		local rest = restC0(motor)
		preview.rest[motor] = rest
		motor:SetAttribute("bobeRS_PreviewC0", tostring(rest))
	end
	local started = os.clock()
	local length = clipLength(doc)
	local ticks = 0
	setStatus("Previewing", true)
	setStatus("PreviewMotors", #motors)
	task.spawn(function()
		while preview.active and preview.generation == generation do
			if RunService:IsRunning() then
				-- The Animator drives the rig in Run/Play: give it the rest
				-- pose back and resume the preview when the playtest stops.
				if preview.posed then
					for motor, rest in preview.rest do
						if motor.Parent then
							motor.C0 = rest
						end
					end
					preview.posed = false
					setStatus("PreviewPaused", "run mode")
				end
			else
				if not preview.posed then
					preview.posed = true
					setStatus("PreviewPaused", "")
				end
				local t = clipTime(doc, os.clock() - started, length)
				for _, motor in preview.motors do
					local part = motor.Part1 and motor.Part1.Name
					local pose = part and poseAt(doc, part, t) or CFrame.new()
					motor.C0 = preview.rest[motor] * pose
				end
				ticks += 1
				if ticks % 10 == 0 then
					setStatus("PreviewTime", string.format("%.3f", t))
				end
			end
			task.wait(1 / SAMPLE_FPS)
		end
	end)
end

-- A preview from a previous session may still hold the rig: restore it.
local function recoverPreview()
	for _, instance in Workspace:GetDescendants() do
		if instance:IsA("Motor6D") then
			local stored = instance:GetAttribute("bobeRS_PreviewC0")
			if stored then
				local rest = parseCFrame(stored)
				if rest then
					instance.C0 = rest
				end
				instance:SetAttribute("bobeRS_PreviewC0", nil)
			end
		end
	end
end

-- ---------------------------------------------------------------------------
-- KeyframeSequence playback
-- ---------------------------------------------------------------------------

local function buildPose(entry, parent)
	local pose = Instance.new("Pose")
	pose.Name = entry.name or "Pose"
	pose.Weight = entry.weight or 1
	pose.CFrame = poseCFrame(entry)
	local style = enumOf(Enum.PoseEasingStyle, entry.easingStyle)
	if style then
		pose.EasingStyle = style
	end
	local direction = enumOf(Enum.PoseEasingDirection, entry.easingDirection)
	if direction then
		pose.EasingDirection = direction
	end
	for _, child in entry.children or {} do
		buildPose(child, pose)
	end
	pose.Parent = parent
	return pose
end

local function buildSequence(doc)
	local sequence = Instance.new("KeyframeSequence")
	sequence.Name = doc.name or "bobeRS Clip"
	sequence.Loop = doc.loop == true
	sequence.Priority = enumOf(Enum.AnimationPriority, doc.priority)
		or Enum.AnimationPriority.Action
	local keyframes = {}
	for _, entry in doc.keyframes or {} do
		local keyframe = Instance.new("Keyframe")
		keyframe.Name = entry.name or "Keyframe"
		keyframe.Time = entry.time or 0
		for _, root in entry.poses or {} do
			buildPose(root, keyframe)
		end
		keyframe.Parent = sequence
		table.insert(keyframes, keyframe)
	end
	-- Markers ride on the nearest keyframe, best effort: KeyframeMarker is not
	-- creatable from a script in every Studio version.
	for _, marker in doc.markers or {} do
		local nearest = nil
		for _, keyframe in keyframes do
			if
				not nearest
				or math.abs(keyframe.Time - (marker.time or 0))
					< math.abs(nearest.Time - (marker.time or 0))
			then
				nearest = keyframe
			end
		end
		if nearest then
			pcall(function()
				local instance = Instance.new("KeyframeMarker")
				instance.Name = marker.name or "Marker"
				instance.Value = marker.value or 0
				instance.Parent = nearest
			end)
		end
	end
	return sequence
end

local function rigOf(instance)
	if instance:IsA("Model") and instance:FindFirstChildOfClass("Humanoid") then
		return instance
	end
	local model = instance:FindFirstAncestorOfClass("Model")
	if model and model:FindFirstChildOfClass("Humanoid") then
		return model
	end
	return nil
end

-- The selected rig first, then the first rig in Workspace whose RigType
-- matches the clip (any rig as a fallback).
local function findRig(wanted)
	for _, instance in Selection:Get() do
		local rig = rigOf(instance)
		if rig then
			return rig
		end
	end
	local fallback = nil
	for _, instance in Workspace:GetChildren() do
		local rig = rigOf(instance)
		if rig then
			local humanoid = rig:FindFirstChildOfClass("Humanoid")
			local name = humanoid.RigType == Enum.HumanoidRigType.R15 and "R15" or "R6"
			if not wanted or name == string.upper(wanted) then
				return rig
			end
			fallback = fallback or rig
		end
	end
	return fallback
end

-- Returns ok, then the registered animation id or an error message.
local function play(doc, seq)
	normalize(doc)
	local rig = findRig(doc.rig)
	if not rig then
		return false, "no rig: select an R6/R15 rig in Workspace"
	end
	local humanoid = rig:FindFirstChildOfClass("Humanoid")
	local animator = humanoid:FindFirstChildOfClass("Animator")
	if not animator then
		animator = Instance.new("Animator")
		animator.Parent = humanoid
	end
	local status = statusFolder()
	local sequence = buildSequence(doc)
	for _, child in status:GetChildren() do
		if child:IsA("KeyframeSequence") then
			child:Destroy()
		end
	end
	sequence.Parent = status
	local ok, assetId = pcall(function()
		return KeyframeSequenceProvider:RegisterKeyframeSequence(sequence)
	end)
	if not ok then
		return false, "RegisterKeyframeSequence: " .. tostring(assetId)
	end
	local animation = status:FindFirstChild("Animation")
	if not animation then
		animation = Instance.new("Animation")
		animation.Name = "Animation"
		animation.Parent = status
	end
	animation.AnimationId = assetId
	if currentTrack then
		currentTrack:Stop(0.1)
		currentTrack = nil
	end
	local okPlay, track = pcall(function()
		local loaded = animator:LoadAnimation(animation)
		loaded.Priority = sequence.Priority
		loaded.Looped = sequence.Loop
		-- Played even in edit mode, where the Animator does not evaluate it:
		-- the track is already running when the user starts Run/Play.
		loaded:Play()
		return loaded
	end)
	if not okPlay then
		return false, "LoadAnimation: " .. tostring(track)
	end
	currentTrack = track
	driveFace(doc, rig)
	startPreview(doc, rig)
	setStatus("LastSeq", seq)
	setStatus("Rig", rig:GetFullName())
	setStatus("AnimationId", assetId)
	setStatus("KeyframeCount", #sequence:GetChildren())
	setStatus("TrackPlaying", track.IsPlaying)
	setStatus("RunMode", RunService:IsRunning())
	return true, assetId
end

local function ack(payload)
	pcall(function()
		HttpService:PostAsync(BRIDGE_URL .. "/ack", HttpService:JSONEncode(payload))
	end)
end

local function poll(force)
	local ok, body = pcall(function()
		return HttpService:GetAsync(BRIDGE_URL .. "/clip", true)
	end)
	if not ok then
		noteError(tostring(body))
		return
	end
	local okDecode, decoded = pcall(function()
		return HttpService:JSONDecode(body)
	end)
	if not okDecode then
		noteError("bad clip payload: " .. tostring(decoded))
		return
	end
	local seq = decoded.seq or 0
	local publishedAt = decoded.publishedAt or 0
	setStatus("LastSeq", seq)
	if not decoded.clip then
		return
	end
	if not force and publishedAt <= lastPlayedAt then
		return
	end
	local played, detail = play(decoded.clip, seq)
	if played then
		lastPlayedAt = publishedAt
		lastError = nil
		setStatus("LastError", "")
		print(("[bobeRS bridge] played %s on %s (seq %d)"):format(detail, decoded.clip.rig or "rig", seq))
	else
		noteError(detail)
	end
	ack({
		seq = seq,
		status = played and "played" or "error",
		detail = detail,
		rig = decoded.clip.rig,
	})
end

autoButton.Click:Connect(function()
	auto = not auto
	autoButton:SetActive(auto)
end)
autoButton:SetActive(auto)
playButton.Click:Connect(function()
	poll(true)
end)
stopButton.Click:Connect(function()
	if currentTrack then
		currentTrack:Stop(0.2)
		currentTrack = nil
		setStatus("TrackPlaying", false)
	end
	stopFace()
	stopPreview()
end)

task.spawn(recoverPreview)

task.spawn(function()
	while true do
		task.wait(POLL_SECONDS)
		if auto then
			-- Polling before a place is open can fail in every possible way;
			-- keep the loop alive and try again.
			pcall(poll, false)
		end
	end
end)
