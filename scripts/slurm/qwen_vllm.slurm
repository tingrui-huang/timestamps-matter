#!/bin/bash
# Serve a Qwen model with vLLM on one node and run the four conditions of a task.
#
#   sbatch --array=0-3 scripts/slurm/qwen_vllm.slurm            # NBA, Qwen3.6-35B-A3B
#   TASK=gdelt sbatch --array=0-3 scripts/slurm/qwen_vllm.slurm
#   MODEL=Qwen/Qwen3.5-9B TP=1 MAX_LEN=65536 sbatch --gpus-per-node=1 --array=0-3 scripts/slurm/qwen_vllm.slurm
#
# Submit from the repository root, after data/fetch.py and data/build.py.
# Edit the partition and the environment lines for your cluster.
#
# What the paper used:
#   Qwen3.6-35B-A3B   2 x H100, TP=2, or 4 x A100-40GB, TP=4 (the weights do
#                     not leave room for the cache on 2 x 40GB); context 131072
#   Qwen3.5-9B        1 x A100-40GB, TP=1; context 65536
# Only the hardware and the tensor-parallel split differ between these
# setups; the decoding settings are the defaults of tsworld/run.py.
#
# A question whose result file exists is skipped, so a job that times out
# can be submitted again.
#
#SBATCH --job-name=tsworld
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=72
#SBATCH --gpus-per-node=4
#SBATCH --time=06:00:00
#SBATCH --output=slurm-%A_%a.out

set -uo pipefail

TASK="${TASK:-nba}"
MODEL="${MODEL:-Qwen/Qwen3.6-35B-A3B}"
TP="${TP:-4}"
MAX_LEN="${MAX_LEN:-131072}"
OUT="${OUT:-outputs/$(basename "${MODEL}" | tr 'A-Z' 'a-z')}"

CONDS=(full relative no_ts shuffled)
COND="${CONDS[${SLURM_ARRAY_TASK_ID}]}"
PORT=$((8760 + SLURM_ARRAY_TASK_ID))

# --- your environment: an env with vllm, and CUDA ---
# source ~/miniforge3/etc/profile.d/conda.sh && conda activate vllm
# module load CUDA
# export HF_HOME=/path/to/hf_cache HF_HUB_OFFLINE=1

LOG="vllm_${SLURM_JOB_ID}_${COND}.log"
vllm serve "${MODEL}" --port "${PORT}" --tensor-parallel-size "${TP}" \
  --max-model-len "${MAX_LEN}" --reasoning-parser qwen3 --language-model-only \
  > "${LOG}" 2>&1 &
VP=$!
trap "kill ${VP} 2>/dev/null || true" EXIT
for _ in $(seq 1 240); do
  curl -sf "http://127.0.0.1:${PORT}/v1/models" > /dev/null && break
  kill -0 "${VP}" 2>/dev/null || { echo "vLLM exited during startup" >&2; tail -n 60 "${LOG}" >&2; exit 1; }
  sleep 10
done
curl -sf "http://127.0.0.1:${PORT}/v1/models" > /dev/null || { echo "vLLM not ready" >&2; exit 1; }

python -m tsworld.run --task "${TASK}" --condition "${COND}" --out "${OUT}" \
  --backend openai --base-url "http://127.0.0.1:${PORT}/v1" --model "${MODEL}"
