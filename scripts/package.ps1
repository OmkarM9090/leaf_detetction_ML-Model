$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

$Root = Split-Path -Parent $PSScriptRoot
$DistDir = Join-Path $Root "dist_package"
$SourceZip = Join-Path $Root "leafguard-ai-source.zip"
$FullZip = Join-Path $Root "leafguard-ai-with-artifact.zip"

if (Test-Path $DistDir) { Remove-Item -Recurse -Force $DistDir }
if (Test-Path $SourceZip) { Remove-Item -Force $SourceZip }
if (Test-Path $FullZip) { Remove-Item -Force $FullZip }

New-Item -ItemType Directory -Path $DistDir | Out-Null

$IncludeDirs = @("backend", "configs", "docs", "examples", "leafguard_sdk", "ml", "notebooks", "reports", "scripts", "tests", ".github")
foreach ($d in $IncludeDirs) {
    $src = Join-Path $Root $d
    if (Test-Path $src) {
        Copy-Item -Recurse -Force $src (Join-Path $DistDir $d)
    }
}

# Copy frontend without node_modules or dist
$FeDst = Join-Path $DistDir "frontend"
New-Item -ItemType Directory -Path $FeDst | Out-Null
Get-ChildItem -Path (Join-Path $Root "frontend") -Exclude "node_modules", "dist" | Copy-Item -Recurse -Destination $FeDst

# Copy root docs & configs
$RootFiles = @(
    ".gitignore", ".dockerignore", ".env.example", "CHANGELOG.md", "Dockerfile",
    "GOAL.md", "GOAL_PRODUCTION_PILOT.md", "MODEL_CARD.md", "PRD.md", "PRD_PRODUCTION_PILOT.md",
    "pyproject.toml", "README.md", "RELEASE_CHECKLIST.md", "STATUS.md",
    "requirements.txt", "requirements-runtime.txt"
)
foreach ($f in $RootFiles) {
    $fp = Join-Path $Root $f
    if (Test-Path $fp) { Copy-Item -Force $fp $DistDir }
}

# Strip __pycache__ / .pytest_cache
Get-ChildItem -Path $DistDir -Recurse -Directory -Include "__pycache__", ".pytest_cache" | Remove-Item -Recurse -Force

Compress-Archive -Path "$DistDir\*" -DestinationPath $SourceZip -CompressionLevel Optimal
$SrcSizeMB = [math]::Round((Get-Item $SourceZip).Length / 1MB, 3)
Write-Host "Source-only ZIP: $SourceZip ($SrcSizeMB MB)"

# Create source + artifact ZIP from active manifest
$ManifestSrc = Join-Path $Root "artifacts\manifest.json"
$ActiveName = "leafguard_mv3small.pt"
if (Test-Path $ManifestSrc) {
    $ActiveName = (Get-Content $ManifestSrc -Raw | ConvertFrom-Json).artifact_filename
}
$ArtifactSrc = Join-Path $Root "artifacts\$ActiveName"
$DetectorSrc = Join-Path $Root "artifacts\leafguard_ssdlite_leaf.pt"
if (Test-Path $ArtifactSrc) {
    $ArtDst = Join-Path $DistDir "artifacts"
    New-Item -ItemType Directory -Path $ArtDst -Force | Out-Null
    Copy-Item -Force $ArtifactSrc $ArtDst
    if (Test-Path $DetectorSrc) { Copy-Item -Force $DetectorSrc $ArtDst }
    if (Test-Path $ManifestSrc) { Copy-Item -Force $ManifestSrc $ArtDst }
    Compress-Archive -Path "$DistDir\*" -DestinationPath $FullZip -CompressionLevel Optimal
    $FullSizeMB = [math]::Round((Get-Item $FullZip).Length / 1MB, 3)
    Write-Host "Source+Artifact ZIP: $FullZip ($FullSizeMB MB)"
}

Remove-Item -Recurse -Force $DistDir
