#!/usr/bin/env bash
# End-to-end Hugging Face Jobs script for SynthForge-SQL:
#   1. Install dependencies & serve a vLLM teacher model (with prefix caching)
#   2. Generate & curate ~1,000 synthetic Text-to-SQL samples across 140 Spider train DBs
#   3. Upload curated Parquet/JSONL dataset + Dataset Card to HF Hub immediately
#   4. Run controlled 4-way LoRA SFT ablation on Qwen2.5-1.5B-Instruct:
#        Base (0-shot) | Raw (1,000) | Raw (All) | Curated (1,000)
#   5. Evaluate all 4 on official Spider Dev (1,034 queries, 20 unseen DBs) & upload results
set -euo pipefail

HUB_REPO="${HUB_REPO:-Adarshraj31415/synthforge-sql}"
RUN_NAME="${RUN_NAME:-spider_v1}"
TEACHER_MODEL="${TEACHER_MODEL:-Qwen/Qwen2.5-Coder-14B-Instruct}"
STUDENT_MODEL="${STUDENT_MODEL:-Qwen/Qwen2.5-1.5B-Instruct}"
NUM_PROMPTS="${NUM_PROMPTS:-2600}"
CANDIDATES="${CANDIDATES:-4}"
TARGET_SFT_SIZE="${TARGET_SFT_SIZE:-1112}"
SKIP_GEN="${SKIP_GEN:-0}"
SPIDER_DIR="/tmp/spider"
RUN_DIR="artifacts/runs/${RUN_NAME}"

export TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_PROGRESS_BARS=1
export MPLCONFIGDIR="/tmp/mpl"

upload_run() {
  python -c "
from huggingface_hub import HfApi
api = HfApi()
api.create_repo('${HUB_REPO}', repo_type='dataset', exist_ok=True)
api.upload_folder(folder_path='${RUN_DIR}', repo_id='${HUB_REPO}', repo_type='dataset', path_in_repo='${RUN_NAME}')
print('[HF Upload] Synced ${RUN_DIR} -> https://huggingface.co/datasets/${HUB_REPO}/tree/main/${RUN_NAME}', flush=True)
"
}

echo "=== [1/6] Installing dependencies (SKIP_GEN=${SKIP_GEN}) ==="
apt-get update -qq && apt-get install -y -qq git curl build-essential
pip install -q uv
if [ "${SKIP_GEN}" = "1" ]; then
  pip uninstall -y -q torchvision torchaudio || true
  uv pip install --python "$(which python)" --no-cache \
    "torch>=2.6" "jinja2>=3.1.6" transformers peft accelerate datasets huggingface_hub \
    duckdb pyarrow sqlglot pyyaml pydantic httpx scikit-learn datasketch numpy matplotlib
  echo "=== [2-4/6] Downloading existing ${RUN_NAME} artifacts + Spider dev DBs ==="
  python -c "
from huggingface_hub import snapshot_download
from src.spider_data import download_spider
snapshot_download('${HUB_REPO}', repo_type='dataset', allow_patterns='${RUN_NAME}/*', local_dir='artifacts/runs')
download_spider('${SPIDER_DIR}')
print('[Resume] Downloaded ${RUN_NAME} and Spider successfully.', flush=True)
"
  wc -l "${RUN_DIR}/01_raw_sft_baseline.jsonl" "${RUN_DIR}/07_curated_sft_train.jsonl"
else
  pip uninstall -y -q torchvision torchaudio || true
  uv pip install --python "$(which python)" --no-cache \
    vllm transformers peft accelerate datasets sentence-transformers huggingface_hub \
    duckdb pyarrow sqlglot pyyaml pydantic datasketch httpx numpy scikit-learn tqdm matplotlib

  echo "=== [2/6] Starting vLLM teacher server (${TEACHER_MODEL}) ==="
  setsid python -m vllm.entrypoints.openai.api_server \
    --model "${TEACHER_MODEL}" \
    --dtype bfloat16 \
    --port 8000 \
    --max-model-len 4096 \
    --gpu-memory-utilization 0.88 \
    --enable-prefix-caching \
    --disable-log-requests \
    > /tmp/vllm.log 2>&1 &
  VLLM_PID=$!

  for i in $(seq 1 120); do
    if curl -sf http://localhost:8000/v1/models > /dev/null; then
      echo "vLLM server is ready after $((i * 5))s!"
      break
    fi
    if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
      echo "ERROR: vLLM exited unexpectedly. Last 80 lines of /tmp/vllm.log:"
      tail -n 80 /tmp/vllm.log
      exit 1
    fi
    sleep 5
  done

  if ! curl -sf http://localhost:8000/v1/models > /dev/null; then
    echo "ERROR: vLLM timed out waiting to start. Last 80 lines of /tmp/vllm.log:"
    tail -n 80 /tmp/vllm.log
    exit 1
  fi

  echo "=== [3/6] Running SynthForge-SQL pipeline on Spider (140 train DBs) ==="
  python -m src.run_pipeline \
    --run-name "${RUN_NAME}" \
    --backend openai_compatible \
    --base-url http://localhost:8000/v1 \
    --model "${TEACHER_MODEL}" \
    --spider-dir "${SPIDER_DIR}" \
    --download-spider \
    --no-include-seeds \
    --num-prompts "${NUM_PROMPTS}" \
    --candidates "${CANDIDATES}" \
    --concurrency 64 \
    --target-sft-size "${TARGET_SFT_SIZE}" \
    --val-ratio 0.10 \
    --diversity-max-cosine 0.88 \
    --embedding-backend sentence-transformers

  echo "=== [4/6] Stopping vLLM process group & syncing curated dataset ==="
  kill -TERM -- "-${VLLM_PID}" 2>/dev/null || true
  sleep 8
  kill -9 -- "-${VLLM_PID}" 2>/dev/null || true
  sleep 4
  nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
  wc -l "${RUN_DIR}/01_raw_sft_baseline.jsonl" "${RUN_DIR}/07_curated_sft_train.jsonl"
  upload_run
fi

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "=== [5/6] Evaluating Base & running 3 LoRA SFT ablations (${STUDENT_MODEL}) ==="
if [ ! -f "${RUN_DIR}/eval_base.json" ]; then
  python -m src.eval_sql \
    --model-path "${STUDENT_MODEL}" \
    --spider-dir "${SPIDER_DIR}" \
    --batch-size 32 \
    --output-json "${RUN_DIR}/eval_base.json"
  upload_run
else
  echo "[Skip] ${RUN_DIR}/eval_base.json already exists."
fi

if [ ! -f "${RUN_DIR}/eval_raw_1000.json" ]; then
  python -m src.train_ablation \
    --model-name "${STUDENT_MODEL}" \
    --train-jsonl "${RUN_DIR}/01_raw_sft_baseline.jsonl" \
    --max-samples 1000 \
    --epochs 2 --batch-size 4 --grad-accum 4 --lr 1e-4 --seed 42 \
    --output-dir checkpoints/raw_1000
  cp checkpoints/raw_1000/train_metrics.json "${RUN_DIR}/train_raw_1000.json"
  python -m src.eval_sql \
    --model-path "${STUDENT_MODEL}" \
    --adapter-path checkpoints/raw_1000 \
    --spider-dir "${SPIDER_DIR}" \
    --batch-size 64 \
    --output-json "${RUN_DIR}/eval_raw_1000.json"
  upload_run
fi

if [ ! -f "${RUN_DIR}/eval_raw_all.json" ]; then
  python -m src.train_ablation \
    --model-name "${STUDENT_MODEL}" \
    --train-jsonl "${RUN_DIR}/01_raw_sft_baseline.jsonl" \
    --epochs 2 --batch-size 4 --grad-accum 4 --lr 1e-4 --seed 42 \
    --output-dir checkpoints/raw_all
  cp checkpoints/raw_all/train_metrics.json "${RUN_DIR}/train_raw_all.json"
  python -m src.eval_sql \
    --model-path "${STUDENT_MODEL}" \
    --adapter-path checkpoints/raw_all \
    --spider-dir "${SPIDER_DIR}" \
    --batch-size 64 \
    --output-json "${RUN_DIR}/eval_raw_all.json"
  upload_run
fi

if [ ! -f "${RUN_DIR}/eval_curated.json" ]; then
  python -m src.train_ablation \
    --model-name "${STUDENT_MODEL}" \
    --train-jsonl "${RUN_DIR}/07_curated_sft_train.jsonl" \
    --max-samples 1000 \
    --epochs 2 --batch-size 4 --grad-accum 4 --lr 1e-4 --seed 42 \
    --output-dir checkpoints/curated
  cp checkpoints/curated/train_metrics.json "${RUN_DIR}/train_curated.json"
  python -m src.eval_sql \
    --model-path "${STUDENT_MODEL}" \
    --adapter-path checkpoints/curated \
    --spider-dir "${SPIDER_DIR}" \
    --batch-size 64 \
    --output-json "${RUN_DIR}/eval_curated.json"
  upload_run
fi

if [ -f "${RUN_DIR}/07_curated_sft_v2_train.jsonl" ] && [ ! -f "${RUN_DIR}/eval_curated_v2.json" ]; then
  echo "=== Running Round 2: Curated v2 (complexity-stratified, 1,000 rows) ==="
  python -m src.train_ablation \
    --model-name "${STUDENT_MODEL}" \
    --train-jsonl "${RUN_DIR}/07_curated_sft_v2_train.jsonl" \
    --max-samples 1000 \
    --epochs 2 --batch-size 4 --grad-accum 4 --lr 1e-4 --seed 42 \
    --output-dir checkpoints/curated_v2
  cp checkpoints/curated_v2/train_metrics.json "${RUN_DIR}/train_curated_v2.json"
  python -m src.eval_sql \
    --model-path "${STUDENT_MODEL}" \
    --adapter-path checkpoints/curated_v2 \
    --spider-dir "${SPIDER_DIR}" \
    --batch-size 64 \
    --output-json "${RUN_DIR}/eval_curated_v2.json"
fi

echo "=== [6/6] Plotting ablation comparison & uploading final artifacts ==="
python -m src.plot_ablation \
  --run-dir "${RUN_DIR}" \
  --output-png "${RUN_DIR}/ablation_chart.png" \
  --title "Spider Dev (n=1,034) — Qwen2.5-1.5B-Instruct Ablation"
upload_run
echo "=== ALL DONE ==="
