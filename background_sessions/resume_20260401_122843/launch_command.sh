#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1
source /root/miniconda3/etc/profile.d/conda.sh
conda activate bevplace2
cd /root/grad_ws/BEVPlace2
exec python main.py --dataset bevplace --mode train --load_from /root/grad_ws/BEVPlace2/runs/Apr01_11-49-13 --ckpt latest --nEpochs 40 --batchSize 1 --numNeg 4 --cacheBatchSize 32 --threads 4
