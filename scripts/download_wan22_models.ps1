param(
    [string]$ProjectModelsDir = (Join-Path (Split-Path $PSScriptRoot -Parent) "models"),
    [string]$LegacyComfyModelsDir = "$env:USERPROFILE\Documents\ComfyUI\models",
    [string]$Quant = "Q4_K_M"
)

$ErrorActionPreference = "Stop"

# Wait for any active curl download writing to the legacy ComfyUI folder before moving files
$activeCurl = Get-Process curl -ErrorAction SilentlyContinue
if ($activeCurl) {
    Write-Host "Waiting for active curl download (PID $($activeCurl.Id -join ', ')) to finish..." -ForegroundColor Yellow
    $activeCurl | Wait-Process
}

$files = @(
    @{
        Name = "Wan2.2-TI2V-5B-$Quant.gguf"
        Sub  = "unet"
        Url  = "https://huggingface.co/unsloth/Wan2.2-TI2V-5B-GGUF/resolve/main/Wan2.2-TI2V-5B-$Quant.gguf"
    },
    @{
        Name = "Wan2.2_VAE.safetensors"
        Sub  = "vae"
        Url  = "https://huggingface.co/unsloth/Wan2.2-TI2V-5B-GGUF/resolve/main/VAE/Wan2.2_VAE.safetensors"
    },
    @{
        Name = "umt5-xxl-encoder-$Quant.gguf"
        Sub  = "text_encoders"
        Url  = "https://huggingface.co/city96/umt5-xxl-encoder-gguf/resolve/main/umt5-xxl-encoder-$Quant.gguf"
    }
)

foreach ($f in $files) {
    $destDir = Join-Path $ProjectModelsDir $f.Sub
    $dest = Join-Path $destDir $f.Name
    $legacy = Join-Path (Join-Path $LegacyComfyModelsDir $f.Sub) $f.Name
    New-Item -ItemType Directory -Path $destDir -Force | Out-Null

    # Move any file downloaded earlier into Documents\ComfyUI\models into the project models/ folder
    if ((Test-Path $legacy) -and -not (Test-Path $dest)) {
        Write-Host "`nMoving $($f.Name) -> $dest" -ForegroundColor Cyan
        Move-Item -Path $legacy -Destination $dest -Force
    }

    Write-Host "`n=== Ensuring $($f.Name) -> $dest ===" -ForegroundColor Cyan
    curl.exe -L -C - --retry 5 --retry-delay 5 --progress-bar -o $dest $f.Url
    if ($LASTEXITCODE -ne 0) {
        Write-Warning "Download exited with code $LASTEXITCODE for $($f.Name). Re-run this script to resume."
    } else {
        $sizeGB = [math]::Round((Get-Item $dest).Length / 1GB, 2)
        Write-Host "Ready: $($f.Name) ($sizeGB GB)" -ForegroundColor Green
    }
}

Write-Host "`nAll Wan2.2-TI2V-5B files are stored in $ProjectModelsDir." -ForegroundColor Green
Write-Host "ComfyUI reads them automatically via Documents\ComfyUI\extra_model_paths.yaml."
