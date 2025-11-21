#!/bin/bash
# Run ACG attack on all 12 CIFAR-10 models
# Synchronized from RUN_ACG/running_sh/running_{0,1,2}.sh

# Set CUBLAS workspace config for deterministic behavior
export CUBLAS_WORKSPACE_CONFIG=:4096:8

# Models from running_0.sh (GPU 0)
echo "=== Starting Group 0 models ==="

echo "[1/12] Rade2021Helper_R18_extra"
uv run python -B ./RUN_ACG/src/run_cifar10_attack.py -o ./RUN_ACG/res/Rade2021Helper_R18_extra -g 0 --param ./RUN_ACG/src/params/robustbench/cifar10/autoconjugate.yaml ./RUN_ACG/src/params/robustbench/cifar10/di.yaml -bs 1000 --cmd_param model_name:str:Rade2021Helper_R18_extra > ./RUN_ACG/res_log/Rade2021Helper_R18_extra.log 2>&1

echo "[2/12] Gowal2020Uncovering_28_10_extra"
uv run python -B ./RUN_ACG/src/run_cifar10_attack.py -o ./RUN_ACG/res/Gowal2020Uncovering_28_10_extra -g 0 --param ./RUN_ACG/src/params/robustbench/cifar10/autoconjugate.yaml ./RUN_ACG/src/params/robustbench/cifar10/di.yaml -bs 300 --cmd_param model_name:str:Gowal2020Uncovering_28_10_extra > ./RUN_ACG/res_log/Gowal2020Uncovering_28_10_extra.log 2>&1

echo "[3/12] Chen2020Adversarial"
uv run python -B ./RUN_ACG/src/run_cifar10_attack.py -o ./RUN_ACG/res/Chen2020Adversarial -g 0 --param ./RUN_ACG/src/params/robustbench/cifar10/autoconjugate.yaml ./RUN_ACG/src/params/robustbench/cifar10/di.yaml -bs 100 --cmd_param model_name:str:Chen2020Adversarial > ./RUN_ACG/res_log/Chen2020Adversarial.log 2>&1

echo "[4/12] Gowal2021Improving_70_16_ddpm_100m"
uv run python -B ./RUN_ACG/src/run_cifar10_attack.py -o ./RUN_ACG/res/Gowal2021Improving_70_16_ddpm_100m -g 0 --param ./RUN_ACG/src/params/robustbench/cifar10/autoconjugate.yaml ./RUN_ACG/src/params/robustbench/cifar10/di.yaml -bs 50 --cmd_param model_name:str:Gowal2021Improving_70_16_ddpm_100m > ./RUN_ACG/res_log/Gowal2021Improving_70_16_ddpm_100m.log 2>&1

# Models from running_1.sh (GPU 1)
echo "=== Starting Group 1 models ==="

echo "[5/12] Rade2021Helper_R18_ddpm"
uv run python -B ./RUN_ACG/src/run_cifar10_attack.py -o ./RUN_ACG/res/Rade2021Helper_R18_ddpm -g 0 --param ./RUN_ACG/src/params/robustbench/cifar10/autoconjugate.yaml ./RUN_ACG/src/params/robustbench/cifar10/di.yaml -bs 1000 --cmd_param model_name:str:Rade2021Helper_R18_ddpm > ./RUN_ACG/res_log/Rade2021Helper_R18_ddpm.log 2>&1

echo "[6/12] Wang2023Better_WRN-28-10"
uv run python -B ./RUN_ACG/src/run_cifar10_attack.py -o ./RUN_ACG/res/Wang2023Better_WRN-28-10 -g 0 --param ./RUN_ACG/src/params/robustbench/cifar10/autoconjugate.yaml ./RUN_ACG/src/params/robustbench/cifar10/di.yaml -bs 300 --cmd_param model_name:str:Wang2023Better_WRN-28-10 > ./RUN_ACG/res_log/Wang2023Better_WRN-28-10.log 2>&1

echo "[7/12] Sehwag2021Proxy"
uv run python -B ./RUN_ACG/src/run_cifar10_attack.py -o ./RUN_ACG/res/Sehwag2021Proxy -g 0 --param ./RUN_ACG/src/params/robustbench/cifar10/autoconjugate.yaml ./RUN_ACG/src/params/robustbench/cifar10/di.yaml -bs 300 --cmd_param model_name:str:Sehwag2021Proxy > ./RUN_ACG/res_log/Sehwag2021Proxy.log 2>&1

echo "[8/12] Gowal2020Uncovering_70_16_extra"
uv run python -B ./RUN_ACG/src/run_cifar10_attack.py -o ./RUN_ACG/res/Gowal2020Uncovering_70_16_extra -g 0 --param ./RUN_ACG/src/params/robustbench/cifar10/autoconjugate.yaml ./RUN_ACG/src/params/robustbench/cifar10/di.yaml -bs 50 --cmd_param model_name:str:Gowal2020Uncovering_70_16_extra > ./RUN_ACG/res_log/Gowal2020Uncovering_70_16_extra.log 2>&1

# Models from running_2.sh (GPU 2)
echo "=== Starting Group 2 models ==="

echo "[9/12] Sehwag2021Proxy_R18"
uv run python -B ./RUN_ACG/src/run_cifar10_attack.py -o ./RUN_ACG/res/Sehwag2021Proxy_R18 -g 0 --param ./RUN_ACG/src/params/robustbench/cifar10/autoconjugate.yaml ./RUN_ACG/src/params/robustbench/cifar10/di.yaml -bs 1000 --cmd_param model_name:str:Sehwag2021Proxy_R18 > ./RUN_ACG/res_log/Sehwag2021Proxy_R18.log 2>&1

echo "[10/12] Rebuffi2021Fixing_28_10_cutmix_ddpm"
uv run python -B ./RUN_ACG/src/run_cifar10_attack.py -o ./RUN_ACG/res/Rebuffi2021Fixing_28_10_cutmix_ddpm -g 0 --param ./RUN_ACG/src/params/robustbench/cifar10/autoconjugate.yaml ./RUN_ACG/src/params/robustbench/cifar10/di.yaml -bs 300 --cmd_param model_name:str:Rebuffi2021Fixing_28_10_cutmix_ddpm > ./RUN_ACG/res_log/Rebuffi2021Fixing_28_10_cutmix_ddpm.log 2>&1

echo "[11/12] Rade2021Helper_extra"
uv run python -B ./RUN_ACG/src/run_cifar10_attack.py -o ./RUN_ACG/res/Rade2021Helper_extra -g 0 --param ./RUN_ACG/src/params/robustbench/cifar10/autoconjugate.yaml ./RUN_ACG/src/params/robustbench/cifar10/di.yaml -bs 300 --cmd_param model_name:str:Rade2021Helper_extra > ./RUN_ACG/res_log/Rade2021Helper_extra.log 2>&1

echo "[12/12] Rebuffi2021Fixing_70_16_cutmix_extra"
uv run python -B ./RUN_ACG/src/run_cifar10_attack.py -o ./RUN_ACG/res/Rebuffi2021Fixing_70_16_cutmix_extra -g 0 --param ./RUN_ACG/src/params/robustbench/cifar10/autoconjugate.yaml ./RUN_ACG/src/params/robustbench/cifar10/di.yaml -bs 50 --cmd_param model_name:str:Rebuffi2021Fixing_70_16_cutmix_extra > ./RUN_ACG/res_log/Rebuffi2021Fixing_70_16_cutmix_extra.log 2>&1

echo "=== All 12 models completed! ==="
