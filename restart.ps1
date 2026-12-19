<#
.SYNOPSIS
    Start or restart DECOMPOST Studio on http://127.0.0.1:7870.
.DESCRIPTION
    Stops any existing process listening on the target port, then launches
    DECOMPOST from the project's .venv in the current console window.
.PARAMETER Port
    Port to run DECOMPOST on (default: 7870).
.PARAMETER HostAddress
    Host address to bind to (default: 127.0.0.1).
.PARAMETER NoBrowser
    Do not automatically open a browser tab (passed through to decompost).
#>
param(
    [int]$Port = 7870,
    [string]$HostAddress = "127.0.0.1",
    [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$DecompostExe = Join-Path $RepoRoot ".venv\Scripts\decompost.exe"

if (-not (Test-Path $DecompostExe)) {
    Write-Error "Could not find $DecompostExe. Make sure the .venv is installed."
    exit 1
}

# Stop any existing process listening on the target port
$existing = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue |
    Select-Object -ExpandProperty OwningProcess -Unique

if ($existing) {
    foreach ($procId in $existing) {
        if ($procId -and $procId -ne 0) {
            Write-Host "Stopping existing process on port $Port (PID $procId)..." -ForegroundColor Yellow
            Stop-Process -Id $procId -Force -ErrorAction SilentlyContinue
        }
    }
    Start-Sleep -Milliseconds 600
}

$argsList = @("--host", $HostAddress, "--port", "$Port")
if ($NoBrowser) {
    $argsList += "--no-browser"
}

Write-Host "Starting DECOMPOST Studio at http://${HostAddress}:${Port} ..." -ForegroundColor Cyan
Set-Location $RepoRoot
& $DecompostExe @argsList
