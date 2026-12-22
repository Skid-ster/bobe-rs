# Runs the Bob parity test under WSL.
#
#   $env:BOB_PARITY_BOB = "wsl.exe -e bob"          # or a full path to bob
#   $env:BOB_PARITY_CHECKOUT = "C:\src\bob"         # optional
#   .\parity\run-parity.ps1
#
# Extra arguments go to the test filter, e.g. `.\parity\run-parity.ps1 --nocapture`.
param(
    [string]$Bob = $env:BOB_PARITY_BOB,
    [string]$Checkout = $env:BOB_PARITY_CHECKOUT
)
$ErrorActionPreference = "Stop"
if (-not $Bob) { $Bob = "wsl.exe -e bob" }
$env:BOB_PARITY_BOB = $Bob
if ($Checkout) { $env:BOB_PARITY_CHECKOUT = $Checkout }
Set-Location (Split-Path -Parent $PSScriptRoot)
cargo test --test parity -- --ignored parity_against_the_real_bob_engine --nocapture
