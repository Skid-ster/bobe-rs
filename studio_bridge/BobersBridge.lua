--[[
    BobersBridge: the Studio half of the bobeRS animation bridge.

    It polls the local mailbox that `bobers-mcp` serves (GET /clip), rebuilds
    the clip as a KeyframeSequence, registers it with KeyframeSequenceProvider,
    loads the result as an Animation and plays it on the selected R6/R15 rig.
    Each result is reported back (POST /ack) and written to
    ServerStorage.BobersBridge for inspection.

    Playback note: Studio's Animator does not evaluate AnimationTracks in edit
    mode (verified: weight 0, time frozen), so the track is loaded and playing
    but the rig only moves once the place runs (Playtest or Run). The plugin
    leaves the track playing, so Run/Play shows the clip immediately.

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
end)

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
