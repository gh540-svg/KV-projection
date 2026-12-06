param(
    [Parameter(Mandatory = $true)]
    [string]$RemoteProject,
    [string]$RemoteHost = "22173342@wolffe.cdms.westernsydney.edu.au",
    [string]$LocalModelRoot = "",
    [string]$PythonCommand = "python",
    [switch]$RemoveLocalAfterUpload
)

$ErrorActionPreference = "Stop"
$ProjectDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path

if (-not $LocalModelRoot) {
    $LocalModelRoot = Join-Path $ProjectDir "models"
}
$LocalModelRoot = [IO.Path]::GetFullPath($LocalModelRoot)
New-Item -ItemType Directory -Force -Path $LocalModelRoot | Out-Null
$LocalDrive = [IO.DriveInfo]::new([IO.Path]::GetPathRoot($LocalModelRoot))
$FreeGb = $LocalDrive.AvailableFreeSpace / 1GB
Write-Host ("Local model storage available: {0:N1} GB" -f $FreeGb)

$Models = @(
    @{ Repo = "Qwen/Qwen3-0.6B"; Folder = "Qwen3-0.6B" },
    @{ Repo = "Qwen/Qwen3-14B"; Folder = "Qwen3-14B" }
)

function Invoke-SshCommandWithRetry([string]$Command, [int]$Attempts = 3) {
    for ($Attempt = 1; $Attempt -le $Attempts; $Attempt++) {
        $Output = @(& ssh $RemoteHost $Command)
        $ExitCode = $LASTEXITCODE
        if ($ExitCode -eq 0) {
            return $Output
        }
        if ($Attempt -lt $Attempts) {
            Write-Warning "SSH command failed (attempt $Attempt/$Attempts); retrying in 5 seconds..."
            Start-Sleep -Seconds 5
        }
    }
    throw "SSH command failed after $Attempts attempts: $Command"
}

function Test-LocalModelComplete([string]$ModelDir) {
    if (-not (Test-Path -LiteralPath (Join-Path $ModelDir "config.json") -PathType Leaf)) {
        return $false
    }
    if (-not (Test-Path -LiteralPath (Join-Path $ModelDir "tokenizer_config.json") -PathType Leaf)) {
        return $false
    }
    if ((Split-Path -Leaf $ModelDir) -eq "Qwen3-0.6B") {
        $SingleWeights = Join-Path $ModelDir "model.safetensors"
        if (-not (Test-Path -LiteralPath $SingleWeights -PathType Leaf)) {
            return $false
        }
        $ExpectedSha = "F47F71177F32BCD101B7573EC9171E6A57F4F4D31148D38E382306F42996874B"
        return (Get-FileHash -Algorithm SHA256 -LiteralPath $SingleWeights).Hash -eq $ExpectedSha
    }
    $IndexPath = Join-Path $ModelDir "model.safetensors.index.json"
    if (Test-Path -LiteralPath $IndexPath -PathType Leaf) {
        try {
            $Index = Get-Content -LiteralPath $IndexPath -Raw | ConvertFrom-Json
            $RequiredShards = @($Index.weight_map.PSObject.Properties.Value | Sort-Object -Unique)
            if ($RequiredShards.Count -eq 0) {
                return $false
            }
            foreach ($Shard in $RequiredShards) {
                if (-not (Test-Path -LiteralPath (Join-Path $ModelDir $Shard) -PathType Leaf)) {
                    return $false
                }
            }
            return $true
        }
        catch {
            return $false
        }
    }
    return Test-Path -LiteralPath (Join-Path $ModelDir "model.safetensors") -PathType Leaf
}

$DownloadCode = @'
import sys
import json
from pathlib import Path
from huggingface_hub import snapshot_download

repo_id, local_dir = sys.argv[1], sys.argv[2]
print(f"Downloading {repo_id} to {local_dir}", flush=True)
snapshot = snapshot_download(repo_id=repo_id, local_dir=local_dir, max_workers=8)
weights = list(Path(snapshot).glob("*.safetensors"))
if not weights:
    raise RuntimeError(f"No safetensors found after downloading {repo_id}")
for path in Path(snapshot).glob("*.json"):
    json.loads(path.read_text(encoding="utf-8"))
size_gb = sum(path.stat().st_size for path in weights) / 1e9
print(f"Verified {repo_id}: {len(weights)} weight files, {size_gb:.2f} GB", flush=True)
'@

Invoke-SshCommandWithRetry "mkdir -p '$RemoteProject/models'" | Out-Null

foreach ($Model in $Models) {
    $LocalDir = Join-Path $LocalModelRoot $Model.Folder
    $Staging = "$RemoteProject/.model_upload_$($Model.Folder)"
    $Final = "$RemoteProject/models/$($Model.Folder)"

    $FinalStateCommand = 'if test -f ''{0}/config.json'' && test "$(find ''{0}'' -maxdepth 1 -type f -name ''*.safetensors'' | wc -l)" -gt 0; then printf complete; elif test -e ''{0}''; then printf invalid; else printf absent; fi' -f $Final
    if ($Model.Folder -eq "Qwen3-0.6B") {
        $FinalStateCommand = 'if test -f ''{0}/config.json'' && test "$(sha256sum ''{0}/model.safetensors'' | cut -d '' '' -f1)" = ''f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b''; then printf complete; elif test -e ''{0}''; then printf invalid; else printf absent; fi' -f $Final
    }
    $FinalState = ((Invoke-SshCommandWithRetry $FinalStateCommand) -join "`n").Trim()
    if ($FinalState -eq 'complete') {
        Write-Host "Remote model already complete: $Final"
        continue
    }
    if ($FinalState -ne 'absent') {
        throw "Remote model destination exists but is incomplete: $Final"
    }

    $LocalModelComplete = Test-LocalModelComplete $LocalDir
    if ($LocalModelComplete) {
        Write-Host "Complete local model already present; skipping Hub download: $LocalDir"
    }
    else {
        $CurrentFreeGb = $LocalDrive.AvailableFreeSpace / 1GB
        $RequiredModelFreeGb = if ($Model.Folder -eq "Qwen3-14B") { 29 } else { 2 }
        if ($CurrentFreeGb -lt $RequiredModelFreeGb) {
            $SpaceError = (
                "{0:N1} GB free, but {1} GB is required before preparing {2}. " +
                "Completed earlier models remain verified remotely; free space and rerun to resume."
            ) -f $CurrentFreeGb, $RequiredModelFreeGb, $Model.Repo
            throw $SpaceError
        }
        Write-Host ("Space check for {0}: {1:N1} GB free" -f $Model.Repo, $CurrentFreeGb)
        $env:HF_HUB_DISABLE_XET = "1"
        $DownloadScript = Join-Path ([IO.Path]::GetTempPath()) (
            "download-qwen-{0}.py" -f [guid]::NewGuid().ToString("N")
        )
        try {
            [IO.File]::WriteAllText(
                $DownloadScript,
                $DownloadCode,
                [Text.UTF8Encoding]::new($false)
            )
            & $PythonCommand $DownloadScript $Model.Repo $LocalDir
            if ($LASTEXITCODE -ne 0) {
                throw "Download failed for $($Model.Repo) with exit code $LASTEXITCODE"
            }
        }
        finally {
            if (Test-Path -LiteralPath $DownloadScript -PathType Leaf) {
                Remove-Item -LiteralPath $DownloadScript -Force
            }
        }
        if (-not (Test-LocalModelComplete $LocalDir)) {
            throw "Downloaded model failed completeness validation: $LocalDir"
        }
    }

    Invoke-SshCommandWithRetry "mkdir -p '$Staging'" | Out-Null

    Write-Host "Uploading $($Model.Repo) to $RemoteHost file by file..."
    Write-Host "Completed files are skipped if this command is run again."
    $LocalFiles = @(Get-ChildItem -LiteralPath $LocalDir -Recurse -File | Where-Object {
        $Relative = $_.FullName.Substring($LocalDir.Length).TrimStart([char[]]@('\', '/'))
        -not ($Relative -eq '.cache' -or $Relative.StartsWith('.cache\') -or $Relative.StartsWith('.cache/'))
    } | ForEach-Object {
        $Relative = $_.FullName.Substring($LocalDir.Length).TrimStart([char[]]@('\', '/')).Replace('\', '/')
        $Parent = if ($Relative.Contains('/')) {
            $Relative.Substring(0, $Relative.LastIndexOf('/'))
        } else {
            "."
        }
        [PSCustomObject]@{
            File = $_
            Relative = $Relative
            Parent = $Parent
        }
    })

    function Get-RemoteSizeMap([string]$Directory) {
        $Lines = @(Invoke-SshCommandWithRetry "cd '$Directory' && find . -type f -printf '%P\t%s\n'")
        $Sizes = @{}
        foreach ($Line in $Lines) {
            $Parts = $Line -split "`t", 2
            if ($Parts.Count -eq 2) {
                $Sizes[$Parts[0]] = $Parts[1]
            }
        }
        return $Sizes
    }

    $RemoteSizes = Get-RemoteSizeMap $Staging
    $PendingFiles = @($LocalFiles | Where-Object {
        -not $RemoteSizes.ContainsKey($_.Relative) -or
        $RemoteSizes[$_.Relative] -ne $_.File.Length.ToString()
    })
    $SkippedCount = $LocalFiles.Count - $PendingFiles.Count
    Write-Host "Already verified remotely: $SkippedCount files"

    foreach ($Group in ($PendingFiles | Group-Object Parent)) {
        $RemoteParentDir = if ($Group.Name -eq '.') { $Staging } else { "$Staging/$($Group.Name)" }
        Invoke-SshCommandWithRetry "mkdir -p '$RemoteParentDir'" | Out-Null
        $GroupBytes = ($Group.Group | ForEach-Object { $_.File.Length } | Measure-Object -Sum).Sum
        Write-Host ("Sending {0} files to {1} ({2:N2} GB)..." -f $Group.Count, $Group.Name, ($GroupBytes / 1GB))
        $SourceFiles = @($Group.Group | ForEach-Object { $_.File.FullName })
        & scp @SourceFiles "${RemoteHost}:${RemoteParentDir}/"
        if ($LASTEXITCODE -ne 0) {
            throw "Upload interrupted; rerun the same command to skip completed files and resume"
        }
    }

    $RemoteSizes = Get-RemoteSizeMap $Staging
    $BadFiles = @($LocalFiles | Where-Object {
        -not $RemoteSizes.ContainsKey($_.Relative) -or
        $RemoteSizes[$_.Relative] -ne $_.File.Length.ToString()
    })
    if ($BadFiles.Count -gt 0) {
        throw "Remote size verification failed for $($BadFiles.Count) files; rerun to resume"
    }

    $Verify = 'set -euo pipefail; ' +
        'test -f ''{0}/config.json''; ' +
        'test "$(find ''{0}'' -maxdepth 1 -type f -name ''*.safetensors'' | wc -l)" -gt 0; ' +
        '"/home/22173342/conda-envs/esdgrpo310/bin/python" -c ''import json,pathlib,sys; root=pathlib.Path(sys.argv[1]); [json.loads(path.read_text(encoding="utf-8")) for path in root.glob("*.json")]'' ''{0}''; ' +
        'test ! -e ''{1}''; ' +
        'mv ''{0}'' ''{1}''; ' +
        'du -sh ''{1}'''
    if ($Model.Folder -eq "Qwen3-0.6B") {
        $Verify = 'test "$(sha256sum ''{0}/model.safetensors'' | cut -d '' '' -f1)" = ''f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b''; ' + $Verify
    }
    $Verify = $Verify -f $Staging, $Final
    Invoke-SshCommandWithRetry $Verify | ForEach-Object { Write-Host $_ }

    if ($RemoveLocalAfterUpload) {
        $ResolvedRoot = [IO.Path]::GetFullPath($LocalModelRoot).TrimEnd([char[]]@('\', '/')) + [IO.Path]::DirectorySeparatorChar
        $ResolvedModel = [IO.Path]::GetFullPath($LocalDir)
        if (-not $ResolvedModel.StartsWith($ResolvedRoot, [StringComparison]::OrdinalIgnoreCase)) {
            throw "Refusing to remove a model directory outside LocalModelRoot: $ResolvedModel"
        }
        Write-Host "Remote copy verified; removing local transfer copy: $ResolvedModel"
        Remove-Item -LiteralPath $ResolvedModel -Recurse -Force
    }
}

Write-Host "Synchronizing launchers that support uploaded model directories..."
$LauncherFiles = @(
    "configs\wolffe\exp1_sft_small.yaml",
    "configs\wolffe\exp1_sft_large.yaml",
    "scripts\wolffe\submit_exp1.sh",
    "scripts\wolffe\exp1_train.sh",
    "scripts\wolffe\exp1_analyze.sh"
)
foreach ($RelativePath in $LauncherFiles) {
    $LocalFile = Join-Path $ProjectDir $RelativePath
    $RemoteRelativePath = $RelativePath.Replace("\", "/")
    & scp $LocalFile "${RemoteHost}:${RemoteProject}/${RemoteRelativePath}"
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to synchronize launcher file: $RelativePath"
    }
}

Write-Host ""
Write-Host "Both official Qwen snapshots are uploaded. In Wolffe Bash, export:"
Write-Host "export QWEN_SMALL_MODEL=`"$RemoteProject/models/Qwen3-0.6B`""
Write-Host "export QWEN_LARGE_MODEL=`"$RemoteProject/models/Qwen3-14B`""
