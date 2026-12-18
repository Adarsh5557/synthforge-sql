param(
    [string]$RepoUrl = "https://github.com/Adarsh5557/synthforge-sql.git",
    [string]$HubRepo = "Adarshraj31415/synthforge-sql",
    [string]$RunName = "spider_v1",
    [string]$TeacherModel = "Qwen/Qwen2.5-Coder-14B-Instruct",
    [string]$StudentModel = "Qwen/Qwen2.5-1.5B-Instruct",
    [int]$NumPrompts = 2600,
    [int]$Candidates = 4,
    [int]$TargetSftSize = 1112,
    [string]$Flavor = "a100-large",
    [string]$Timeout = "60m",
    [switch]$SkipGen,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$hfExe = "C:\Users\adars\loop-transformer-exp\.venv\Scripts\hf.exe"
if (-not (Test-Path $hfExe)) {
    throw "hf.exe not found at $hfExe"
}

$boot = "set -e; apt-get update -qq && apt-get install -y -qq git; git clone $RepoUrl synthforge-sql && cd synthforge-sql && sed -i 's/\r$//' scripts/run_hf_job.sh && bash scripts/run_hf_job.sh"

$cliArgs = @(
    "jobs", "run",
    "--flavor", $Flavor,
    "--timeout", $Timeout,
    "--secrets", "HF_TOKEN",
    "--name", "synthforge-sql",
    "-e", "HUB_REPO=$HubRepo",
    "-e", "RUN_NAME=$RunName",
    "-e", "TEACHER_MODEL=$TeacherModel",
    "-e", "STUDENT_MODEL=$StudentModel",
    "-e", "NUM_PROMPTS=$NumPrompts",
    "-e", "CANDIDATES=$Candidates",
    "-e", "TARGET_SFT_SIZE=$TargetSftSize",
    "-e", "SKIP_GEN=$(if ($SkipGen) { '1' } else { '0' })"
)
if ($DryRun) {
    $cliArgs += "--dry-run"
}
$cliArgs += @(
    "pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime",
    "bash", "-lc", $boot
)

Write-Host "Launching SynthForge-SQL ($RunName) on $Flavor (timeout $Timeout) -> $HubRepo ..." -ForegroundColor Cyan
& $hfExe @cliArgs
