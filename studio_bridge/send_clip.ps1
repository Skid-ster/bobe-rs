<#
.SYNOPSIS
  Sends one pose_clip call to bobers-mcp and holds the server open so the
  BobersBridge Studio plugin can poll the clip from the local mailbox.

.DESCRIPTION
  This is the no-client demo of the bridge: it speaks the MCP stdio protocol
  (initialize, notifications/initialized, tools/call pose_clip) to a fresh
  bobers-mcp process, then sleeps for -HoldSeconds while the plugin's
  GET http://127.0.0.1:7878/clip picks the clip up. The server exits when the
  hold ends.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File studio_bridge\send_clip.ps1

.EXAMPLE
  # a walk instead of the default wave, held for two minutes
  .\send_clip.ps1 -HoldSeconds 120 -Clip '{"rig":"r6","length":2,"poses":[{"t":0,"joint":"Right Shoulder","euler":[0,0,0]},{"t":1,"joint":"Right Shoulder","euler":[-90,0,0]}]}'
#>
param(
	[string]$Mcp = (Join-Path $PSScriptRoot '..\target\debug\bobers-mcp.exe'),
	[int]$Port = 7878,
	[int]$HoldSeconds = 120,
	[int]$DelaySeconds = 0,
	[string]$Clip = '{"rig":"r6","length":1.0,"fps":30,"looped":true,"name":"BobersWave","priority":"Action","poses":[{"t":0,"joint":"Right Shoulder","euler":[0,0,0]},{"t":0.35,"joint":"Right Shoulder","euler":[-90,0,0],"style":"Sine","dir":"InOut"},{"t":0.7,"joint":"Right Shoulder","euler":[0,0,0],"style":"Sine","dir":"InOut"}]}'
)

$Mcp = (Resolve-Path $Mcp).Path
# The bridge listens where bobers-mcp is told to; the plugin polls 7878 by
# default (its bridgeUrl plugin setting overrides that).
$env:BOBERS_BRIDGE_PORT = "$Port"

$startInfo = [System.Diagnostics.ProcessStartInfo]::new()
$startInfo.FileName = $Mcp
$startInfo.UseShellExecute = $false
$startInfo.RedirectStandardInput = $true
$process = [System.Diagnostics.Process]::Start($startInfo)

$initialize = '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"studio-bridge-send","version":"0"}}}'
$initialized = '{"jsonrpc":"2.0","method":"notifications/initialized"}'
$call = '{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"pose_clip","arguments":' + $Clip + '}}'

Write-Host "bobers-mcp: $Mcp (bridge port $Port)"
if ($DelaySeconds -gt 0) {
	# Give the Studio plugin time to load and adopt the current sequence, so
	# the clip sent below counts as new.
	Write-Host "waiting $DelaySeconds s before sending the clip"
	Start-Sleep -Seconds $DelaySeconds
}
$process.StandardInput.WriteLine($initialize)
$process.StandardInput.WriteLine($initialized)
$process.StandardInput.WriteLine($call)
$process.StandardInput.Flush()
Write-Host "sent pose_clip: $Clip"
Write-Host "holding $HoldSeconds s for the Studio plugin"

try {
	Start-Sleep -Seconds $HoldSeconds
}
finally {
	if (-not $process.HasExited) {
		$process.Kill()
	}
}
