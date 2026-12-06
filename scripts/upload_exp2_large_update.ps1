param(
    [string]$RemoteHost = "22173342@wolffe.cdms.westernsydney.edu.au",
    [string]$RemoteProject = "/bigdata/users/22173342/experiments/EvoStrategy/qwen3_continual_baselines/kv_learning_math_exp1_7500_20261103_173614",
    [int]$RetryAttempts = 5,
    [int]$RetryDelaySeconds = 10
)

$ErrorActionPreference = "Stop"

function Invoke-ScpWithRetry {
    param(
        [string]$Source,
        [string]$Destination
    )
    for ($Attempt = 1; $Attempt -le $RetryAttempts; $Attempt++) {
        & scp `
            -o ConnectTimeout=30 `
            -o ConnectionAttempts=3 `
            -o ServerAliveInterval=30 `
            -o ServerAliveCountMax=6 `
            $Source $Destination
        $ExitCode = $LASTEXITCODE
        if ($ExitCode -eq 0) {
            return
        }
        if ($Attempt -eq $RetryAttempts) {
            throw "Upload failed after $RetryAttempts attempts; last exit code $ExitCode"
        }
        $Delay = $RetryDelaySeconds * $Attempt
        Write-Warning "SCP failed on attempt $Attempt/$RetryAttempts; retrying in $Delay seconds."
        Start-Sleep -Seconds $Delay
    }
}

function Invoke-SshWithRetry {
    param(
        [string]$Command
    )
    for ($Attempt = 1; $Attempt -le $RetryAttempts; $Attempt++) {
        & ssh `
            -o ConnectTimeout=30 `
            -o ConnectionAttempts=3 `
            -o ServerAliveInterval=30 `
            -o ServerAliveCountMax=6 `
            $RemoteHost $Command
        $ExitCode = $LASTEXITCODE
        if ($ExitCode -eq 0) {
            return
        }
        if ($Attempt -eq $RetryAttempts) {
            throw "Remote validation failed after $RetryAttempts attempts; last exit code $ExitCode"
        }
        $Delay = $RetryDelaySeconds * $Attempt
        Write-Warning "SSH failed on attempt $Attempt/$RetryAttempts; retrying in $Delay seconds."
        Start-Sleep -Seconds $Delay
    }
}

$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$RelativeFiles = @(
    "pyproject.toml",
    "kvtrajectory/editing/schema.py",
    "kvtrajectory/editing/inspect.py",
    "kvtrajectory/editing/editor.py",
    "kvtrajectory/editing/controller.py",
    "kvtrajectory/editing/dense_inspector.py",
    "kvtrajectory/editing/experiment.py",
    "kvtrajectory/editing/trajectory_rollout.py",
    "kvtrajectory/cli/run_trajectory_rollout.py",
    "kvtrajectory/cli/show_controller_reasoning.py",
    "configs/wolffe/exp2_trajectory_one_step.yaml",
    "configs/wolffe/exp2_trajectory_autonomous.yaml",
    "configs/wolffe/exp2_base_full_history.yaml",
    "scripts/wolffe/exp2_rollout.sh",
    "scripts/wolffe/exp2_one_step.sh",
    "scripts/wolffe/exp2_base_full_history.sh",
    "scripts/wolffe/submit_exp2_trajectory.sh",
    "scripts/wolffe/submit_exp2_autonomous.sh",
    "scripts/wolffe/submit_exp2_base_full_history.sh"
)

foreach ($RelativePath in $RelativeFiles) {
    $LocalPath = Join-Path $ProjectRoot $RelativePath
    if (-not (Test-Path -LiteralPath $LocalPath -PathType Leaf)) {
        throw "Missing update file: $LocalPath"
    }
}

$Archive = Join-Path $env:TEMP ("kv_exp2_large_update_{0}.tar.gz" -f ([guid]::NewGuid()))
try {
    Push-Location $ProjectRoot
    try {
        & tar -czf $Archive @RelativeFiles
        if ($LASTEXITCODE -ne 0) {
            throw "Could not create update archive"
        }
    }
    finally {
        Pop-Location
    }

    $ArchiveSize = [math]::Round((Get-Item -LiteralPath $Archive).Length / 1KB, 1)
    Write-Host "Uploading Experiment-2 dense-thinking update ($ArchiveSize KiB)..."
    Invoke-ScpWithRetry `
        -Source $Archive `
        -Destination "${RemoteHost}:${RemoteProject}/.exp2_large_update.tar.gz"

    $RemoteCommand = "cd '$RemoteProject' && tar -xzf .exp2_large_update.tar.gz && rm -f .exp2_large_update.tar.gz && `$HOME/conda-envs/esdgrpo310/bin/python -m compileall -q kvtrajectory && bash -n scripts/wolffe/exp2_one_step.sh scripts/wolffe/exp2_rollout.sh scripts/wolffe/submit_exp2_trajectory.sh scripts/wolffe/exp2_base_full_history.sh scripts/wolffe/submit_exp2_base_full_history.sh && grep -E 'controller_model:|target_model:|teacher_model:|controller_quantization_bits:|target_dtype:|source_trajectory_steps:|candidate_layers:|controller_observe_target_behavior:|controller_autonomous_self_improvement:' configs/wolffe/exp2_base_full_history.yaml && grep -q 'effective_merged_lora_update' kvtrajectory/editing/inspect.py && grep -q 'changed_element_fraction' kvtrajectory/editing/editor.py && grep -q '_canonicalize_proposal_object' kvtrajectory/editing/controller.py && grep -q '0.6B layer 25 is NOT thereby 14B layer 25' kvtrajectory/editing/controller.py && grep -q 'MUST complete at least one inspection round' kvtrajectory/editing/controller.py && grep -q 'requested all' kvtrajectory/editing/controller.py && grep -q 'rows must be a JSON array' kvtrajectory/editing/schema.py"
    Invoke-SshWithRetry -Command $RemoteCommand

    Write-Host "Experiment-2 dense-thinking update uploaded and validated."
}
finally {
    if (Test-Path -LiteralPath $Archive) {
        Remove-Item -LiteralPath $Archive -Force
    }
}
