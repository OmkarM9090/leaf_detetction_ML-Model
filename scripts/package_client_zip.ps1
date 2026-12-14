$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

$Root = Split-Path -Parent $PSScriptRoot
$Stage = Join-Path $Root "dist_client_package"
$OutZip = Join-Path $Root "leafguard-pluto-client-delivery.zip"

if (Test-Path $Stage) { Remove-Item -Recurse -Force $Stage }
if (Test-Path $OutZip) { Remove-Item -Force $OutZip }

New-Item -ItemType Directory -Path $Stage | Out-Null

# 1. SDK, ML inference modules, and Examples
Copy-Item -Recurse -Force (Join-Path $Root "leafguard_sdk") (Join-Path $Stage "leafguard_sdk")
Copy-Item -Recurse -Force (Join-Path $Root "examples") (Join-Path $Stage "examples")

$MlDst = Join-Path $Stage "ml"
New-Item -ItemType Directory -Path $MlDst | Out-Null
foreach ($f in @("__init__.py", "model.py", "detector.py")) {
    Copy-Item -Force (Join-Path $Root "ml\$f") $MlDst
}

# 2. Artifacts (active v3.0.0 + detector + safe pkl + manifest)
$ArtDst = Join-Path $Stage "artifacts"
New-Item -ItemType Directory -Path $ArtDst | Out-Null
foreach ($f in @("manifest.json", "leafguard_effb0.pt", "leafguard_effb0.onnx", "leafguard_effb0_state.pkl", "leafguard_ssdlite_leaf.pt")) {
    $src = Join-Path $Root "artifacts\$f"
    if (Test-Path $src) { Copy-Item -Force $src $ArtDst }
}

# 3. Configs & Reports
$CfgDst = Join-Path $Stage "configs"
New-Item -ItemType Directory -Path $CfgDst | Out-Null
foreach ($f in @("model_config.json", "labels.json", "thresholds.json", "knowledge_base.json")) {
    Copy-Item -Force (Join-Path $Root "configs\$f") $CfgDst
}

$RepDst = Join-Path $Stage "reports"
New-Item -ItemType Directory -Path $RepDst | Out-Null
foreach ($f in @("evaluation_report.json", "evaluation_report.md", "detector_report.json", "onnx_benchmark_report.json", "pkl_parity_report.json")) {
    $src = Join-Path $Root "reports\$f"
    if (Test-Path $src) { Copy-Item -Force $src $RepDst }
}

# 4. Docs & Root files
$DocDst = Join-Path $Stage "docs"
New-Item -ItemType Directory -Path $DocDst | Out-Null
foreach ($f in @(
    "LeafGuard_Pluto_Integration_Guide.docx",
    "LeafGuard_Student_Lab_Manual.docx",
    "HARDWARE_ACCEPTANCE_CHECKLIST.md",
    "CLIENT_INTEGRATION_REQUIREMENTS.md",
    "DATASET_PROVENANCE.md",
    "SECURITY_AUDIT.md",
    "TROUBLESHOOTING.md",
    "THIRD_PARTY_NOTICES.md",
    "FINAL_QA_REPORT.md",
    "ROLLBACK.md"
)) {
    $src = Join-Path $Root "docs\$f"
    if (Test-Path $src) { Copy-Item -Force $src $DocDst }
}

foreach ($f in @("README.md", "MODEL_CARD.md", "pyproject.toml", "requirements-client.txt")) {
    Copy-Item -Force (Join-Path $Root $f) $Stage
}

Get-ChildItem -Path $Stage -Recurse -Directory -Include "__pycache__", ".pytest_cache" | Remove-Item -Recurse -Force

Compress-Archive -Path "$Stage\*" -DestinationPath $OutZip -CompressionLevel Optimal
$SizeMB = [math]::Round((Get-Item $OutZip).Length / 1MB, 3)
Write-Host "Client Delivery ZIP: $OutZip ($SizeMB MB)"

Remove-Item -Recurse -Force $Stage
