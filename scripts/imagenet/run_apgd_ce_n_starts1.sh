#!/bin/bash
# Run APGD with CrossEntropy Loss (LossIdx0) and n_restarts=1 on 12 ImageNet models

uv run python run_experiments.py --config configs/imagenet/APGD_n_restarts1_LossIdx0.yaml --model_id Salman2020Do_R18
uv run python run_experiments.py --config configs/imagenet/APGD_n_restarts1_LossIdx0.yaml --model_id Salman2020Do_R50
uv run python run_experiments.py --config configs/imagenet/APGD_n_restarts1_LossIdx0.yaml --model_id Wong2020Fast
uv run python run_experiments.py --config configs/imagenet/APGD_n_restarts1_LossIdx0.yaml --model_id Engstrom2019Robustness
uv run python run_experiments.py --config configs/imagenet/APGD_n_restarts1_LossIdx0.yaml --model_id Salman2020Do_50_2

