#!/bin/bash
# Run SetAPGD with n_restarts=1, K=1, LossNum=8 on 12 CIFAR-10 models

uv run python run_experiments.py --config configs/cifar10/SetAPGD_n_starts1_K1L8.yaml --model_id Rade2021Helper_R18_extra --K 5
uv run python run_experiments.py --config configs/cifar10/SetAPGD_n_starts1_K1L8.yaml --model_id Rade2021Helper_R18_ddpm --K 5
uv run python run_experiments.py --config configs/cifar10/SetAPGD_n_starts1_K1L8.yaml --model_id Sehwag2021Proxy_R18 --K 5
uv run python run_experiments.py --config configs/cifar10/SetAPGD_n_starts1_K1L8.yaml --model_id Chen2020Adversarial --K 5
uv run python run_experiments.py --config configs/cifar10/SetAPGD_n_starts1_K1L8.yaml --model_id Gowal2020Uncovering_28_10_extra --K 5
uv run python run_experiments.py --config configs/cifar10/SetAPGD_n_starts1_K1L8.yaml --model_id Wang2023Better_WRN-28-10 --K 5
uv run python run_experiments.py --config configs/cifar10/SetAPGD_n_starts1_K1L8.yaml --model_id Rebuffi2021Fixing_28_10_cutmix_ddpm --K 5
uv run python run_experiments.py --config configs/cifar10/SetAPGD_n_starts1_K1L8.yaml --model_id Sehwag2021Proxy --K 5
uv run python run_experiments.py --config configs/cifar10/SetAPGD_n_starts1_K1L8.yaml --model_id Rade2021Helper_extra --K 5
uv run python run_experiments.py --config configs/cifar10/SetAPGD_n_starts1_K1L8.yaml --model_id Gowal2021Improving_70_16_ddpm_100m --K 5
uv run python run_experiments.py --config configs/cifar10/SetAPGD_n_starts1_K1L8.yaml --model_id Gowal2020Uncovering_70_16_extra --K 5
uv run python run_experiments.py --config configs/cifar10/SetAPGD_n_starts1_K1L8.yaml --model_id Rebuffi2021Fixing_70_16_cutmix_extra --K 5
