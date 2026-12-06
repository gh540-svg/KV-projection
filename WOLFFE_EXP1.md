# Experiment 1 on the Wolffe Slurm cluster

This launcher follows the [Wolffe Remote GPU Operations Guide](https://app.notion.com/p/Remote-GPU-Operations-Guide-Wolffe-Slurm-Cluster-3fd39445fb5f8143b095e53f8e6a1d8c): user `22173342`, offline Hugging Face cache, the existing `esdgrpo310` environment, fresh run tags, dependency-linked jobs, logs, and a TSV submission receipt. The launcher re-audits current Slurm state instead of trusting historical status in the guide.

Current `ampere80` and `hopper140` nodes expose 8 CPUs and 32,000 MB host RAM per node. Each job therefore requests 8 CPUs and 30 GB host RAM. These limits are independent of the A100 80 GB and H200 141 GB GPU memory.

It submits three jobs:

1. Qwen3-0.6B LoRA SFT on one `ampere80` A100 80 GB GPU.
2. Qwen3-14B QLoRA SFT on one `hopper140` H200.
3. KV extraction, ridge mapping, and trajectory comparison on one `hopper140` H200 after both SFT jobs succeed.

The third job automatically pairs the base models, common numbered checkpoints, and both final adapters. The 0.6B run uses micro-batch 4 with accumulation 8; the 14B run uses micro-batch 2 with accumulation 16. Both therefore use effective batch size 32, seed 42, the same dataset and sequence length, and two epochs, so common Trainer step numbers represent the same example exposure.

## 1. Prepare the exact Experiment 1 datasets locally

Run this in a local VS Code Bash terminal from the project folder. It downloads the original
7,500-row MATH training split with worked solutions, converts it to Qwen chat records, and writes
64 separate FineWeb-Edu passages for KV calibration. The command refuses a MATH source whose
training count is not exactly 7,500.

```bash
cd "/c/Users/Scail.WINDOWS-4FTU4OO/Desktop/kv learning" || exit 1
python -m kvtrajectory.cli.prepare_exp1_data \
  --output-dir data/exp1 \
  --calibration-samples 64
wc -l data/exp1/math_train_sft.jsonl data/exp1/fineweb_edu_calibration.jsonl
```

The expected counts are `7500` and `64`. `data/exp1/manifest.json` records SHA-256 hashes and
dataset fingerprints. MATH-500 is not used for SFT. With the Qwen3 tokenizer, this prepared split
has a maximum formatted length of 2,756 tokens; the Wolffe configs use a 3,072-token ceiling.

## 2. Create a fresh remote folder and upload from Windows PowerShell

The upload helper creates a timestamped folder under the approved Wolffe project parent, packages
both code and data, verifies the archive hash remotely, extracts it, and verifies the 7,500-row
count. It refuses to overwrite an existing folder.

```powershell
Set-Location "C:\Users\Scail.WINDOWS-4FTU4OO\Desktop\kv learning"
.\scripts\upload_wolffe_exp1.ps1 -RemoteName "kv_learning_math_exp1_7500_run01"
```

If PowerShell blocks local scripts, use the process-scoped policy below; it changes only the current
PowerShell window:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\scripts\upload_wolffe_exp1.ps1 -RemoteName "kv_learning_math_exp1_7500_run01"
```

The script uses `ssh` and `scp`, so it may ask for the Wolffe password or MFA. It prints the full
remote path after verification. Open that folder with VS Code Remote-SSH before submitting.

### If Wolffe cannot reach Hugging Face and the models are not cached

Download the official snapshots on Windows and upload them to the existing remote project. The
helper requires at least 35 GB of local free space, verifies the safetensor files, stages each
remote upload before moving it into place, and synchronizes the launchers needed to use local model
directories.

```powershell
Set-Location "C:\Users\Scail.WINDOWS-4FTU4OO\Desktop\kv learning"

$RemoteProject = "/bigdata/users/22173342/experiments/EvoStrategy/qwen3_continual_baselines/kv_learning_math_exp1_7500_20261103_173614"

.\scripts\download_upload_qwen_models.ps1 `
  -RemoteProject $RemoteProject `
  -RemoveLocalAfterUpload
```

In low-disk mode, each model is downloaded, uploaded, verified remotely, and then its exact local
transfer directory is removed before the next model begins. This requires about 31 GB free rather
than holding both snapshots at once. Downloads and uploads resume by re-running the command. The
transfer can take considerable time because Qwen3-14B is roughly 30 GB in full precision.

## 3. Connect and submit a pipeline smoke test

This validates cached assets, dependencies, Slurm allocation, QLoRA, checkpoint writing, KV extraction, ridge fitting, and trajectory output. It uses the bundled tiny data and is **not** a scientific result.

```bash
ssh 22173342@wolffe.cdms.westernsydney.edu.au
cd "/bigdata/users/22173342/experiments/EvoStrategy/qwen3_continual_baselines/REPLACE_WITH_NEW_FOLDER" || exit 1

export PROJECT_DIR="$PWD"
export EXP1_MODE=smoke
export RUN_TAG="exp1_smoke_$(date +%Y%m%d_%H%M%S)"
bash scripts/wolffe/submit_exp1.sh
```

## 4. Submit the real 7,500-example MATH experiment

The SFT data and calibration data must be distinct. Both paths are remote paths visible from compute nodes. Do not use `data/examples` in full mode.

```bash
cd "/bigdata/users/22173342/experiments/EvoStrategy/qwen3_continual_baselines/REPLACE_WITH_NEW_FOLDER" || exit 1

export PROJECT_DIR="$PWD"
export QWEN_SMALL_MODEL="$PROJECT_DIR/models/Qwen3-0.6B"
export QWEN_LARGE_MODEL="$PROJECT_DIR/models/Qwen3-14B"
export EXP1_MODE=full
export SFT_DATA_PATH="$PWD/data/exp1/math_train_sft.jsonl"
export CALIBRATION_DATA_PATH="$PWD/data/exp1/fineweb_edu_calibration.jsonl"
export RUN_TAG="exp1_math_$(date +%Y%m%d_%H%M%S)"
bash scripts/wolffe/submit_exp1.sh
```

The launcher refuses full mode if either path points into the bundled `data/examples` directory.

## 5. Monitor

The submission command prints all three job IDs and their exact names. Use those IDs rather than broad cancellation patterns.

```bash
squeue -u "$USER" -o "%.18i %.16P %.34j %.2t %.12M %.12l %.15N %R"
```

For completed or failed jobs:

```bash
sacct -X -j "SMALL_JOB,LARGE_JOB,ANALYSIS_JOB" \
  --format=JobID,JobName%30,Partition,State,Elapsed,TimeLimit,ExitCode,NodeList
```

Every run is stored under:

```text
<NEW_REMOTE_FOLDER>/outputs/<RUN_TAG>/
```

Important artifacts are:

- `submitted_<RUN_TAG>.tsv`: submission receipt;
- `logs/`: Slurm stdout and stderr;
- `sft/`: all Trainer checkpoints and final adapters;
- `checkpoint_pairs.tsv`: exact paired checkpoints;
- `exp1/*_kv/manifest.json`: KV extraction manifests;
- `exp1/*_mapper/manifest.json`: mapping metrics and selections;
- `exp1/trajectory_analysis/`: cross-checkpoint drift outputs.

If either training job fails, Slurm leaves the analysis job pending with a failed dependency. Diagnose the parent and submit a fresh run tag; do not silently remove the dependency or overwrite partial results.

### Network-filesystem stall protection

The training launcher stages each model and the MATH JSONL file into the allocated node's local
scratch directory before Python loads them. Hugging Face datasets, Triton, and TorchInductor caches
are also job-local. This prevents a transient shared-filesystem outage from leaving a live Slurm
job at 0% GPU utilization while its Python process waits in `rpc_wait_bit_killable`. Dataset
tokenization also runs before model/CUDA initialization, using four workers.

Scratch staging is enabled by default. It can be disabled only for diagnosis by exporting
`STAGE_INPUTS_TO_SCRATCH=0`; scientific runs should leave it enabled. If the node does not have
enough local space for the selected model plus a 2 GiB reserve, the job exits before training with
a clear error instead of partially loading the model.
