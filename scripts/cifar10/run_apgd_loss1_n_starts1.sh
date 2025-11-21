#!/bin/bash
# Run APGD with CrossEntropy Loss (LossIdx0) and n_restarts=1 on 12 CIFAR-10 models

uv run python run_experiments.py --config configs/cifar10/APGD_n_restarts1_LossIdx0.yaml --model_id Rade2021Helper_R18_extra --apgd_loss_idx 1
uv run python run_experiments.py --config configs/cifar10/APGD_n_restarts1_LossIdx0.yaml --model_id Rade2021Helper_R18_ddpm --apgd_loss_idx 1
uv run python run_experiments.py --config configs/cifar10/APGD_n_restarts1_LossIdx0.yaml --model_id Sehwag2021Proxy_R18 --apgd_loss_idx 1
uv run python run_experiments.py --config configs/cifar10/APGD_n_restarts1_LossIdx0.yaml --model_id Chen2020Adversarial --apgd_loss_idx 1
uv run python run_experiments.py --config configs/cifar10/APGD_n_restarts1_LossIdx0.yaml --model_id Gowal2020Uncovering_28_10_extra --apgd_loss_idx 1
uv run python run_experiments.py --config configs/cifar10/APGD_n_restarts1_LossIdx0.yaml --model_id Wang2023Better_WRN-28-10 --apgd_loss_idx 1
uv run python run_experiments.py --config configs/cifar10/APGD_n_restarts1_LossIdx0.yaml --model_id Rebuffi2021Fixing_28_10_cutmix_ddpm --apgd_loss_idx 1
uv run python run_experiments.py --config configs/cifar10/APGD_n_restarts1_LossIdx0.yaml --model_id Sehwag2021Proxy --apgd_loss_idx 1
uv run python run_experiments.py --config configs/cifar10/APGD_n_restarts1_LossIdx0.yaml --model_id Rade2021Helper_extra --apgd_loss_idx 1
uv run python run_experiments.py --config configs/cifar10/APGD_n_restarts1_LossIdx0.yaml --model_id Gowal2021Improving_70_16_ddpm_100m --apgd_loss_idx 1
uv run python run_experiments.py --config configs/cifar10/APGD_n_restarts1_LossIdx0.yaml --model_id Gowal2020Uncovering_70_16_extra --apgd_loss_idx 1
uv run python run_experiments.py --config configs/cifar10/APGD_n_restarts1_LossIdx0.yaml --model_id Rebuffi2021Fixing_70_16_cutmix_extra --apgd_loss_idx 1
