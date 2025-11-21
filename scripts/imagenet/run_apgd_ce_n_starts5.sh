#!/bin/bash
# Run APGD with CrossEntropy Loss (LossIdx0) and n_restarts=5 on 5 ImageNet models

uv run python run_experiments.py --config configs/imagenet/APGD_n_restarts1_LossIdx0.yaml --model_id Salman2020Do_R18 --n_restarts 5
uv run python run_experiments.py --config configs/imagenet/APGD_n_restarts1_LossIdx0.yaml --model_id Salman2020Do_R50 --n_restarts 5
uv run python run_experiments.py --config configs/imagenet/APGD_n_restarts1_LossIdx0.yaml --model_id Wong2020Fast --n_restarts 5
uv run python run_experiments.py --config configs/imagenet/APGD_n_restarts1_LossIdx0.yaml --model_id Engstrom2019Robustness --n_restarts 5
uv run python run_experiments.py --config configs/imagenet/APGD_n_restarts1_LossIdx0.yaml --model_id Salman2020Do_50_2 --n_restarts 5
