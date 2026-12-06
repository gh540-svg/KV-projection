param(
    [string]$RemoteName = ("kv_learning_math_exp1_{0}" -f (Get-Date -Format "yyyyMMdd_HHmmss")),
    [string]$RemoteHost = "22173342@wolffe.cdms.westernsydney.edu.au"
)

$ErrorActionPreference = "Stop"

if ($RemoteName -notmatch '^[A-Za-z0-9._-]+$') {
    throw "RemoteName may contain only letters, digits, dot, underscore, and hyphen."
}

$ProjectDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$RemoteParent = "/bigdata/users/22173342/experiments/EvoStrategy/qwen3_continual_baselines"
$RemoteDir = "$RemoteParent/$RemoteName"
$MathFile = Join-Path $ProjectDir "data\exp1\math_train_sft.jsonl"
$CalibrationFile = Join-Path $ProjectDir "data\exp1\fineweb_edu_calibration.jsonl"
$ManifestFile = Join-Path $ProjectDir "data\exp1\manifest.json"

foreach ($RequiredFile in @($MathFile, $CalibrationFile, $ManifestFile)) {
    if (-not (Test-Path -LiteralPath $RequiredFile -PathType Leaf)) {
        throw "Missing required file: $RequiredFile"
    }
}

$MathRows = (Get-Content -LiteralPath $MathFile | Measure-Object -Line).Lines
if ($MathRows -ne 7500) {
    throw "The MATH SFT file must contain exactly 7,500 lines; found $MathRows."
}

$Archive = Join-Path ([IO.Path]::GetTempPath()) (
    "kv-learning-upload-{0}.tar.gz" -f [guid]::NewGuid().ToString("N")
)

try {
    Write-Host "Packaging project and prepared datasets..."
    & tar `
        --exclude="./outputs" `
        --exclude="./tests/_runtime" `
        --exclude="./.pytest_cache" `
        --exclude="./.pytest_tmp" `
        --exclude="./qwen_kv_trajectory.egg-info" `
        --exclude="*/__pycache__" `
        --exclude="*.pyc" `
        -C $ProjectDir `
        -czf $Archive .
    if ($LASTEXITCODE -ne 0) {
        throw "tar failed with exit code $LASTEXITCODE"
    }

    $LocalSha = (Get-FileHash -Algorithm SHA256 -LiteralPath $Archive).Hash.ToLowerInvariant()

    Write-Host "Creating fresh remote folder: $RemoteDir"
    & ssh $RemoteHost "test ! -e '$RemoteDir' && mkdir -p '$RemoteDir'"
    if ($LASTEXITCODE -ne 0) {
        throw "The remote folder could not be created. It may already exist; choose a new RemoteName."
    }

    Write-Host "Uploading archive..."
    & scp $Archive "${RemoteHost}:${RemoteDir}/project.tar.gz"
    if ($LASTEXITCODE -ne 0) {
        throw "scp failed with exit code $LASTEXITCODE"
    }

    $RemoteVerify = 'set -euo pipefail; ' +
        'test "$(sha256sum ''{0}/project.tar.gz'' | cut -d '' '' -f1)" = ''{1}''; ' +
        'tar -xzf ''{0}/project.tar.gz'' -C ''{0}''; ' +
        'test "$(wc -l < ''{0}/data/exp1/math_train_sft.jsonl'')" -eq 7500; ' +
        'test "$(wc -l < ''{0}/data/exp1/fineweb_edu_calibration.jsonl'')" -eq 64; ' +
        'rm -f ''{0}/project.tar.gz''; ' +
        'printf ''Upload verified: %s\n'' ''{0}'''
    $RemoteVerify = $RemoteVerify -f $RemoteDir, $LocalSha

    & ssh $RemoteHost $RemoteVerify
    if ($LASTEXITCODE -ne 0) {
        throw "Remote extraction or verification failed with exit code $LASTEXITCODE"
    }

    Write-Host ""
    Write-Host "Open this folder in VS Code Remote-SSH:"
    Write-Host $RemoteDir
    Write-Host ""
    Write-Host "Then run in the remote Bash terminal:"
    Write-Host "cd `"$RemoteDir`" || exit 1"
    Write-Host 'export PROJECT_DIR="$PWD"'
    Write-Host 'export EXP1_MODE=full'
    Write-Host 'export SFT_DATA_PATH="$PWD/data/exp1/math_train_sft.jsonl"'
    Write-Host 'export CALIBRATION_DATA_PATH="$PWD/data/exp1/fineweb_edu_calibration.jsonl"'
    Write-Host 'export RUN_TAG="exp1_math_$(date +%Y%m%d_%H%M%S)"'
    Write-Host 'bash scripts/wolffe/submit_exp1.sh'
}
finally {
    if (Test-Path -LiteralPath $Archive -PathType Leaf) {
        Remove-Item -LiteralPath $Archive -Force
    }
}
