#!/bin/bash
# Run SetAPGD with n_restarts=1, K=1, LossNum=8 on 5 ImageNet models

uv run python run_experiments.py --config configs/imagenet/SetAPGD_n_starts1_K1L8.yaml --model_id Salman2020Do_R18 --K 5
uv run python run_experiments.py --config configs/imagenet/SetAPGD_n_starts1_K1L8.yaml --model_id Salman2020Do_R50 --K 5
uv run python run_experiments.py --config configs/imagenet/SetAPGD_n_starts1_K1L8.yaml --model_id Wong2020Fast --K 5
uv run python run_experiments.py --config configs/imagenet/SetAPGD_n_starts1_K1L8.yaml --model_id Engstrom2019Robustness --K 5
uv run python run_experiments.py --config configs/imagenet/SetAPGD_n_starts1_K1L8.yaml --model_id Salman2020Do_50_2 --K 5