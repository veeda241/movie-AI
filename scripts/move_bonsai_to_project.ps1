param(
    [string]$ProjectLlmDir = (Join-Path (Split-Path $PSScriptRoot -Parent) "models\llm"),
    [string]$SourceDir = "$env:USERPROFILE\colibri-models\bonsai-9b",
    [int]$ColibriPort = 8080
)

$ErrorActionPreference = "Stop"

# Wait for active coli setup download (read from install-state.json if running)
$stateFile = "$env:LOCALAPPDATA\colibri\install-state.json"
if (Test-Path $stateFile) {
    $state = Get-Content $stateFile -Raw | ConvertFrom-Json
    if ($state.pid) {
        $proc = Get-Process -Id $state.pid -ErrorAction SilentlyContinue
        if ($proc) {
            Write-Host "Waiting for Colibri download (PID $($state.pid), bonsai-9b) to finish..." -ForegroundColor Yellow
            $proc | Wait-Process
        }
    }
}

$dest = Join-Path $ProjectLlmDir "bonsai-9b"
if (-not (Test-Path $SourceDir)) {
    if (Test-Path $dest) {
        Write-Host "bonsai-9b is already in $dest" -ForegroundColor Green
    } else {
        throw "Source folder not found: $SourceDir"
    }
} else {
    if (Test-Path (Join-Path $SourceDir "Ternary-Bonsai-2-9B-Q2_0.gguf.part")) {
        throw "Download still incomplete (.part file present). Let 'coli setup' finish first."
    }
    New-Item -ItemType Directory -Path $ProjectLlmDir -Force | Out-Null
    Write-Host "Moving $SourceDir -> $dest" -ForegroundColor Cyan
    Move-Item -Path $SourceDir -Destination $dest -Force
}

# Update Colibri setup.json so Colibri points to movie-AI\models\llm\bonsai-9b and uses port 8080
$setupFile = "$env:LOCALAPPDATA\colibri\setup.json"
if (Test-Path $setupFile) {
    $setup = Get-Content $setupFile -Raw | ConvertFrom-Json
    $setup.model_dir = $dest
    $setup.models_root = $ProjectLlmDir
    $setup.port = $ColibriPort
    $setup | ConvertTo-Json -Depth 10 | Set-Content -Path $setupFile -Encoding UTF8
    Write-Host "Updated $setupFile (model_dir -> $dest, port -> $ColibriPort)" -ForegroundColor Green
}

Write-Host "`nReady! Start Colibri from the project folder with:" -ForegroundColor Green
Write-Host "& `"$env:USERPROFILE\colibri\colibri-v2.4.0-windows-x86_64\coli.cmd`" serve --model `"$dest`" --port $ColibriPort"
