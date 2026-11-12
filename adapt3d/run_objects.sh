#!/usr/bin/env bash
set -euo pipefail
cd /mnt/nfs_a/lingzhen/SSG/RelateAnything_3D
export CUDA_VISIBLE_DEVICES=GPU-475eecab-8fc1-98ca-212d-1e2746c5a347
export HF_HOME=/mnt/nfs_a/lingzhen/SSG/RelateAnything/.hf_cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
/home/lingzhen/.venvs/relateanything-cu126/bin/python -u -m adapt3d.objects_run
