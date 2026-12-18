param(
    [string]$RepoUrl = "https://github.com/Adarsh5557/synthforge-sql.git",
    [string]$HubRepo = "Adarshraj31415/synthforge-sql",
    [string]$TeacherModel = "Qwen/Qwen2.5-Coder-14B-Instruct",
    [string]$StudentModel = "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    [int]$NumPrompts = 400,
    [int]$Candidates = 6,
    [string]$Flavor = "l40s-1",
    [string]$Timeout = "60m"
)

$ErrorActionPreference = "Stop"
$hfExe = "C:\Users\adars\loop-transformer-exp\.venv\Scripts\hf.exe"
if (-not (Test-Path $hfExe)) {
    throw "hf.exe not found at $hfExe"
}

$remoteCmd = "set -e; " +
    "git clone $RepoUrl synthforge-sql && cd synthforge-sql; " +
    "pip install -q -e '.[embeddings,train]'; " +
    "python -m vllm.entrypoints.openai.api_server --model $TeacherModel --port 8000 --max-model-len 2048 > vllm.log 2>&1 & " +
    "VLLM_PID=`$!; " +
    "until curl -sf http://localhost:8000/v1/models > /dev/null; do sleep 5; done; " +
    "python -m src.run_pipeline --run-name real_v1 --backend openai_compatible --base-url http://localhost:8000/v1 --model $TeacherModel --num-prompts $NumPrompts --candidates $Candidates --embedding-backend sentence-transformers; " +
    "kill `$VLLM_PID || true; sleep 5; " +
    "python -m src.eval_sql --model-path $StudentModel --output-json artifacts/runs/real_v1/eval_base.json; " +
    "python -m src.train_ablation --model-name $StudentModel --train-jsonl artifacts/runs/real_v1/01_raw_sft_baseline.jsonl --output-dir checkpoints/raw_lora; " +
    "python -m src.eval_sql --model-path $StudentModel --adapter-path checkpoints/raw_lora --output-json artifacts/runs/real_v1/eval_raw_sft.json; " +
    "python -m src.train_ablation --model-name $StudentModel --train-jsonl artifacts/runs/real_v1/07_curated_sft_train.jsonl --output-dir checkpoints/curated_lora; " +
    "python -m src.eval_sql --model-path $StudentModel --adapter-path checkpoints/curated_lora --output-json artifacts/runs/real_v1/eval_curated_sft.json; " +
    "python -c `"from huggingface_hub import HfApi; api=HfApi(); api.create_repo('$HubRepo', repo_type='dataset', exist_ok=True); api.upload_folder(folder_path='artifacts/runs/real_v1', repo_id='$HubRepo', repo_type='dataset', path_in_repo='real_v1')`""

Write-Host "Launching SynthForge-SQL generation + ablation on $Flavor -> $HubRepo ..." -ForegroundColor Cyan

& $hfExe jobs run `
    --flavor $Flavor `
    --timeout $Timeout `
    --secrets HF_TOKEN `
    --label name=synthforge-sql `
    vllm/vllm-openai:latest `
    bash -lc $remoteCmd
