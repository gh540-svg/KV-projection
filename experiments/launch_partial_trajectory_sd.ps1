param(
    [string]$Python = "C:\Users\Scail.WINDOWS-4FTU4OO\anaconda3\envs\physrl\python.exe",
    [string[]]$Tasks = @("math", "code", "mmlu")
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$RunDir = Join-Path $ProjectRoot "outputs\partial_trajectory_sd"
$Script = Join-Path $PSScriptRoot "partial_trajectory_sd.py"
$Stdout = Join-Path $RunDir "run.stdout.log"
$Stderr = Join-Path $RunDir "run.stderr.log"
$PidFile = Join-Path $RunDir "run.pid"

New-Item -ItemType Directory -Force -Path $RunDir | Out-Null

if (Test-Path -LiteralPath $PidFile) {
    $ExistingPid = (Get-Content -LiteralPath $PidFile -Raw).Trim()
    if ($ExistingPid -match '^\d+$') {
        $Existing = Get-Process -Id ([int]$ExistingPid) -ErrorAction SilentlyContinue
        if ($null -ne $Existing) {
            Write-Output "Experiment is already running as PID $ExistingPid"
            exit 0
        }
    }
}

$env:HF_HUB_OFFLINE = "1"
$env:HF_DATASETS_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:PYTHONUNBUFFERED = "1"
$env:PYTHONUTF8 = "1"
$env:TOKENIZERS_PARALLELISM = "false"

$Arguments = @(
    "-u",
    ('"' + $Script + '"'),
    "--tasks"
) + $Tasks + @(
    "--ratios", "0.75", "0.50",
    "--n-train", "500",
    "--n-eval", "100",
    "--epochs", "5",
    "--max-new-tokens", "256",
    "--output-dir", ('"' + $RunDir + '"')
)

$Process = Start-Process `
    -FilePath $Python `
    -ArgumentList $Arguments `
    -WorkingDirectory $ProjectRoot `
    -RedirectStandardOutput $Stdout `
    -RedirectStandardError $Stderr `
    -WindowStyle Hidden `
    -PassThru

Set-Content -LiteralPath $PidFile -Value $Process.Id
Write-Output "Started partial-trajectory experiment as PID $($Process.Id)"
Write-Output "Progress: $RunDir\progress.json"
Write-Output "Logs: $Stdout and $Stderr"
