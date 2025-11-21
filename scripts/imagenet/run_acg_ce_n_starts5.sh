#!/bin/bash
# Run ACG attack on 5 ImageNet models
# Synchronized from RUN_ACG/running_sh/running_3.sh

# Set CUBLAS workspace config for deterministic behavior
export CUBLAS_WORKSPACE_CONFIG=:4096:8

echo "=== Starting ImageNet ACG Attack ==="

# Note: Salman2020Do_R18 is commented out in original script
echo "[1/5] Salman2020Do_R18"
uv run python -B ./RUN_ACG/src/run_imagenet_attack.py -o ./RUN_ACG/res/Salman2020Do_R18 -g 0 --param ./RUN_ACG/src/params/robustbench/imagenet/autoconjugate.yaml ./RUN_ACG/src/params/robustbench/imagenet/di.yaml -bs 300 --cmd_param model_name:str:Salman2020Do_R18 > ./RUN_ACG/res_log/Salman2020Do_R18.log 2>&1

echo "[2/5] Wong2020Fast"
uv run python -B ./RUN_ACG/src/run_imagenet_attack.py -o ./RUN_ACG/res/Wong2020Fast -g 0 --param ./RUN_ACG/src/params/robustbench/imagenet/autoconjugate.yaml ./RUN_ACG/src/params/robustbench/imagenet/di.yaml -bs 80 --cmd_param model_name:str:Wong2020Fast > ./RUN_ACG/res_log/Wong2020Fast.log 2>&1

echo "[3/5] Salman2020Do_R50"
uv run python -B ./RUN_ACG/src/run_imagenet_attack.py -o ./RUN_ACG/res/Salman2020Do_R50 -g 0 --param ./RUN_ACG/src/params/robustbench/imagenet/autoconjugate.yaml ./RUN_ACG/src/params/robustbench/imagenet/di.yaml -bs 80 --cmd_param model_name:str:Salman2020Do_R50 > ./RUN_ACG/res_log/Salman2020Do_R50.log 2>&1

echo "[4/5] Engstrom2019Robustness"
uv run python -B ./RUN_ACG/src/run_imagenet_attack.py -o ./RUN_ACG/res/Engstrom2019Robustness -g 0 --param ./RUN_ACG/src/params/robustbench/imagenet/autoconjugate.yaml ./RUN_ACG/src/params/robustbench/imagenet/di.yaml -bs 80 --cmd_param model_name:str:Engstrom2019Robustness > ./RUN_ACG/res_log/Engstrom2019Robustness.log 2>&1

echo "[5/5] Salman2020Do_50_2"
uv run python -B ./RUN_ACG/src/run_imagenet_attack.py -o ./RUN_ACG/res/Salman2020Do_50_2 -g 0 --param ./RUN_ACG/src/params/robustbench/imagenet/autoconjugate.yaml ./RUN_ACG/src/params/robustbench/imagenet/di.yaml -bs 80 --cmd_param model_name:str:Salman2020Do_50_2 > ./RUN_ACG/res_log/Salman2020Do_50_2.log 2>&1

echo "=== All ImageNet ACG models completed! ==="
