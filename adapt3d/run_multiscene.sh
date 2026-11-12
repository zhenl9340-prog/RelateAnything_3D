#!/usr/bin/env bash
set -euo pipefail
task_root=/mnt/nfs_a/lingzhen/SSG/RelateAnything_3D
task_out=$task_root/outputs/adapt3d/multiscene-20261030-01
task_python=/home/lingzhen/.venvs/relateanything-cu126/bin/python
cd "$task_root"
export CUDA_VISIBLE_DEVICES=GPU-475eecab-8fc1-98ca-212d-1e2746c5a347
export HF_HOME=/mnt/nfs_a/lingzhen/SSG/RelateAnything/.hf_cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
"$task_python" -u -m adapt3d.multiscene train --output "$task_out"
"$task_python" -u -m adapt3d.multiscene evaluate --output "$task_out" > "$task_out/joint-evaluation.log" 2>&1
