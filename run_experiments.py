#!/usr/bin/env python
"""
Experiment Runner - Run attack based on YAML configuration file

Usage:
    python run_experiments.py --config configs/experiment.yaml
    python run_experiments.py --config configs/experiment.yaml --dry-run
"""

import argparse
import subprocess
import sys
import os
import yaml
from typing import Dict, Any, List

FILE_PATH = os.path.abspath(__file__)
ABS_PATH = os.path.dirname(FILE_PATH)
ROOT_PATH = ABS_PATH


def load_yaml_config(config_path: str) -> Dict[str, Any]:
    """Load YAML configuration file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def build_command(base_script: str, params: Dict[str, Any]) -> List[str]:
    """Build command line arguments from parameter dictionary"""
    cmd = [sys.executable, base_script]

    for key, value in params.items():
        if value is None:
            continue

        # Convert parameter name to command line format
        arg_name = f"--{key}"

        # Handle boolean values
        if isinstance(value, bool):
            if value:
                cmd.extend([arg_name, "True"])
        # Handle numeric and string values
        else:
            cmd.extend([arg_name, str(value)])

    return cmd


def parse_override_args(unknown_args: List[str]) -> Dict[str, Any]:
    """Parse command line override arguments"""
    overrides = {}
    i = 0
    while i < len(unknown_args):
        arg = unknown_args[i]
        if arg.startswith('--'):
            key = arg[2:]  # Remove '--' prefix
            # Check if next argument exists and is not another flag
            if i + 1 < len(unknown_args) and not unknown_args[i + 1].startswith('--'):
                value_str = unknown_args[i + 1]
                # Try to parse as number or boolean
                try:
                    # Try int first
                    value = int(value_str)
                except ValueError:
                    try:
                        # Try float
                        value = float(value_str)
                    except ValueError:
                        # Check for boolean
                        if value_str.lower() in ['true', 'false']:
                            value = value_str.lower() == 'true'
                        else:
                            # Keep as string
                            value = value_str
                overrides[key] = value
                i += 2
            else:
                # Flag without value, treat as True
                overrides[key] = True
                i += 1
        else:
            i += 1
    return overrides


def main():
    parser = argparse.ArgumentParser(
        description="Run attack experiment based on YAML configuration",
        epilog="Additional arguments can be passed to override YAML config values.\n"
               "Example: --config cfg.yaml --batch_size 50 --atk_steps 100"
    )
    parser.add_argument(
        "--config", type=str, required=True,
        help="Path to YAML configuration file"
    )
    parser.add_argument(
        "--script", type=str, default="run_attack.py",
        help="Attack script to run (default: run_attack.py)"
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print command without executing"
    )

    # Parse known args and capture unknown args for parameter overrides
    args, unknown_args = parser.parse_known_args()

    # Parse override arguments
    overrides = parse_override_args(unknown_args)

    # Validate paths
    config_path = args.config
    if not os.path.exists(config_path):
        print(f"Error: Configuration file not found: {config_path}")
        return 1

    script_path = os.path.join(ROOT_PATH, args.script)
    if not os.path.exists(script_path):
        print(f"Error: Script not found: {script_path}")
        return 1

    # Load configuration
    print(f"Loading configuration from: {config_path}")
    config = load_yaml_config(config_path)

    # Get parameters
    params = config.get('params', config)

    # Apply command line overrides
    if overrides:
        print(f"\nApplying command line overrides:")
        for key, value in overrides.items():
            old_value = params.get(key, "<not set>")
            params[key] = value
            print(f"  {key}: {old_value} -> {value}")

    # Build command
    cmd = build_command(script_path, params)

    print(f"\n{'='*80}")
    print("EXPERIMENT CONFIGURATION")
    print(f"{'='*80}")
    print(f"Script: {args.script}")
    print(f"Config: {config_path}")
    print(f"\nParameters:")
    for key, value in params.items():
        print(f"  {key}: {value}")
    print(f"\nCommand:")
    print(f"  {' '.join(cmd)}")
    print(f"{'='*80}\n")

    if args.dry_run:
        print("[DRY RUN] Skipping execution\n")
        return 0

    # Run the experiment
    try:
        result = subprocess.run(cmd, check=True)
        print(f"\n{'='*80}")
        print("✓ Experiment completed successfully")
        print(f"{'='*80}\n")
        return result.returncode
    except subprocess.CalledProcessError as e:
        print(f"\n{'='*80}")
        print(f"✗ Experiment failed with error code {e.returncode}")
        print(f"{'='*80}\n")
        return e.returncode
    except KeyboardInterrupt:
        print(f"\n{'='*80}")
        print("✗ Experiment interrupted by user")
        print(f"{'='*80}\n")
        return 130


if __name__ == "__main__":
    sys.exit(main())
