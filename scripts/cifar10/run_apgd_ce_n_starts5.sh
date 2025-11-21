#!/bin/bash
# Run APGD with CrossEntropy Loss (LossIdx0) and n_restarts=5 on 12 CIFAR-10 models

uv run python run_experiments.py --config configs/cifar10/APGD_n_restarts1_LossIdx0.yaml --model_id Rade2021Helper_R18_extra --n_restarts 5
uv run python run_experiments.py --config configs/cifar10/APGD_n_restarts1_LossIdx0.yaml --model_id Rade2021Helper_R18_ddpm --n_restarts 5
uv run python run_experiments.py --config configs/cifar10/APGD_n_restarts1_LossIdx0.yaml --model_id Sehwag2021Proxy_R18 --n_restarts 5
uv run python run_experiments.py --config configs/cifar10/APGD_n_restarts1_LossIdx0.yaml --model_id Chen2020Adversarial --n_restarts 5
uv run python run_experiments.py --config configs/cifar10/APGD_n_restarts1_LossIdx0.yaml --model_id Gowal2020Uncovering_28_10_extra --n_restarts 5
uv run python run_experiments.py --config configs/cifar10/APGD_n_restarts1_LossIdx0.yaml --model_id Wang2023Better_WRN-28-10 --n_restarts 5
uv run python run_experiments.py --config configs/cifar10/APGD_n_restarts1_LossIdx0.yaml --model_id Rebuffi2021Fixing_28_10_cutmix_ddpm --n_restarts 5
uv run python run_experiments.py --config configs/cifar10/APGD_n_restarts1_LossIdx0.yaml --model_id Sehwag2021Proxy --n_restarts 5
uv run python run_experiments.py --config configs/cifar10/APGD_n_restarts1_LossIdx0.yaml --model_id Rade2021Helper_extra --n_restarts 5
uv run python run_experiments.py --config configs/cifar10/APGD_n_restarts1_LossIdx0.yaml --model_id Gowal2021Improving_70_16_ddpm_100m --n_restarts 5
uv run python run_experiments.py --config configs/cifar10/APGD_n_restarts1_LossIdx0.yaml --model_id Gowal2020Uncovering_70_16_extra --n_restarts 5
uv run python run_experiments.py --config configs/cifar10/APGD_n_restarts1_LossIdx0.yaml --model_id Rebuffi2021Fixing_70_16_cutmix_extra --n_restarts 5
