#!/bin/bash
# Run APGD with Loss7 (LossIdx7) and n_restarts=1 on 5 ImageNet models

uv run python run_experiments.py --config configs/imagenet/APGD_n_restarts1_LossIdx0.yaml --model_id Salman2020Do_R18 --apgd_loss_idx 7
uv run python run_experiments.py --config configs/imagenet/APGD_n_restarts1_LossIdx0.yaml --model_id Salman2020Do_R50 --apgd_loss_idx 7
uv run python run_experiments.py --config configs/imagenet/APGD_n_restarts1_LossIdx0.yaml --model_id Wong2020Fast --apgd_loss_idx 7
uv run python run_experiments.py --config configs/imagenet/APGD_n_restarts1_LossIdx0.yaml --model_id Engstrom2019Robustness --apgd_loss_idx 7
uv run python run_experiments.py --config configs/imagenet/APGD_n_restarts1_LossIdx0.yaml --model_id Salman2020Do_50_2 --apgd_loss_idx 7
