#!/usr/bin/env bash
set -euo pipefail
task_root=/mnt/nfs_a/lingzhen/SSG/RelateAnything_3D
task_out=$task_root/outputs/adapt3d/upright-20261029-01
task_python=/home/lingzhen/.venvs/relateanything-cu126/bin/python
cd "$task_root"
export CUDA_VISIBLE_DEVICES=GPU-07c87e93-5525-b2a8-2d2b-c33be487707d
export HF_HOME=/mnt/nfs_a/lingzhen/SSG/RelateAnything/.hf_cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
python3 -m adapt3d.upright_compare prepare --output "$task_out"
for task_mode in 2d 3d; do
  if [[ "$task_mode" == 2d ]]; then task_name=B-2d; else task_name=C-3d; fi
  "$task_python" -u -m adapt3d.run \
    --train "$task_out/manifests/0cac7580-8d6f-2d13-8c9d-d45247b5244b.json" \
    --validation "$task_out/manifests/0ad2d386-79e2-2212-9b40-43d081db442a.json" \
    --mode "$task_mode" --steps 160 --eval-every 40 --max-seconds 600 \
    --output "$task_out/$task_name" > "$task_out/$task_name.log" 2>&1
done
"$task_python" -u -m adapt3d.upright_compare evaluate --output "$task_out" > "$task_out/joint-evaluation.log" 2>&1
