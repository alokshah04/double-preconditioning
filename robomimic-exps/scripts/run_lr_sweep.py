#!/usr/bin/env python
"""
Script to run LR sweep for tool hang image DiT with preconditioned Adam.

Usage:
    # Run sweep with default parameters (20k gradient steps)
    python scripts/run_lr_sweep.py

    # Run with 10k gradient steps
    python scripts/run_lr_sweep.py --gradient_steps 10000

    # Dry run to see commands
    python scripts/run_lr_sweep.py --dry-run
"""

import argparse
import itertools
import subprocess
import sys
from pathlib import Path


# LR sweep grid
LR_SWEEP_GRID = {
    "lr": [1e-5, 3e-5, 5e-5, 1e-4, 3e-4, 5e-4, 1e-3],
}

# Quick test grid
QUICK_GRID = {
    "lr": [1e-4, 3e-4, 5e-4],
}


def generate_commands(
    gradient_steps,
    eval_freq,
    eval_episodes,
    seed,
    grid,
):
    """Generate training commands for LR sweep."""
    commands = []

    for lr in grid["lr"]:
        # Build base command
        cmd = [
            "uv", "run", "examples/train_robomimic.py",
        ]

        # Add fixed parameters
        cmd.extend([
            "task=tool_hang_ph_image",
            "network=sudeepdit",
            "optimization=precond",
            f"optimization.gradient_steps={gradient_steps}",
            "optimization.use_lr_scheduler=true",
            "optimization.auto_resume=false",
            "optimization.batch_size=256",
            "optimization.precond_approx_mode=full",
            "optimization.precond_ema_betas=[0.9,0.9]",
            f"log.eval_episodes={eval_episodes}",
            f"log.eval_freq={eval_freq}",
            "log.wandb_mode=online",
            f"optimization.seed={seed}",
        ])

        # Add LR parameter
        cmd.append(f"optimization.lr={lr}")

        # Create experiment name (will be used as W&B run name)
        exp_name = f"lr_sweep_toolhang_dit_precond_lr{lr}_s{seed}"
        cmd.append(f"log.exp_name={exp_name}")

        commands.append({
            "cmd": cmd,
            "lr": lr,
            "exp_name": exp_name,
        })

    return commands


def run_sweep(commands, dry_run=False):
    """Run the LR sweep."""
    print(f"\n{'='*80}")
    print(f"Starting LR sweep: {len(commands)} experiments")
    print(f"{'='*80}\n")

    if dry_run:
        print("DRY RUN - Commands that would be executed:\n")
        for i, item in enumerate(commands, 1):
            print(f"\n--- Experiment {i}/{len(commands)} ---")
            print(f"Name: {item['exp_name']}")
            print(f"LR: {item['lr']}")
            print(f"Command: {' '.join(item['cmd'])}\n")
        return

    failed = []
    successful = []

    for i, item in enumerate(commands, 1):
        print(f"\n{'='*80}")
        print(f"Experiment {i}/{len(commands)}: {item['exp_name']}")
        print(f"LR: {item['lr']}")
        print(f"{'='*80}\n")

        try:
            result = subprocess.run(
                item["cmd"],
                check=True,
            )

            if result.returncode == 0:
                successful.append(item['exp_name'])
                print(f"\n✓ Experiment completed successfully: {item['exp_name']}")
            else:
                failed.append((item['exp_name'], "Non-zero return code"))
                print(f"\n✗ Experiment failed: {item['exp_name']}")

        except subprocess.CalledProcessError as e:
            failed.append((item['exp_name'], str(e)))
            print(f"\n✗ Experiment failed with error: {e}")
        except KeyboardInterrupt:
            print("\n\nSweep interrupted by user!")
            break

    # Print summary
    print(f"\n{'='*80}")
    print("SWEEP SUMMARY")
    print(f"{'='*80}")
    print(f"Total experiments: {len(commands)}")
    print(f"Successful: {len(successful)}")
    print(f"Failed: {len(failed)}")

    if successful:
        print(f"\n✓ Successful experiments:")
        for name in successful:
            print(f"  - {name}")

    if failed:
        print(f"\n✗ Failed experiments:")
        for name, error in failed:
            print(f"  - {name}: {error}")


def main():
    parser = argparse.ArgumentParser(
        description="Run LR sweep for tool hang image DiT with preconditioned Adam"
    )
    parser.add_argument(
        "--gradient_steps",
        type=int,
        default=20000,
        help="Number of gradient steps (default: 20000, use 10000 for faster sweep)"
    )
    parser.add_argument(
        "--eval_freq",
        type=int,
        default=10000,
        help="Evaluation frequency (default: 2000)"
    )
    parser.add_argument(
        "--eval_episodes",
        type=int,
        default=50,
        help="Number of evaluation episodes (default: 50)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)"
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Use smaller LR grid for quick testing"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands without executing"
    )

    args = parser.parse_args()

    # Select grid
    grid = QUICK_GRID if args.quick else LR_SWEEP_GRID

    print(f"\nConfiguration:")
    print(f"  Task: tool_hang_ph_image")
    print(f"  Network: sudeepdit (DiT)")
    print(f"  Optimizer: precond (Adam with right preconditioning)")
    print(f"  Gradient steps: {args.gradient_steps}")
    print(f"  Eval frequency: {args.eval_freq}")
    print(f"  Eval episodes: {args.eval_episodes}")
    print(f"  Seed: {args.seed}")
    print(f"  W&B mode: online")
    print(f"  Grid size: {len(grid['lr'])} experiments")
    print(f"  LR values: {grid['lr']}")

    # Generate commands
    commands = generate_commands(
        args.gradient_steps,
        args.eval_freq,
        args.eval_episodes,
        args.seed,
        grid,
    )

    # Run sweep
    run_sweep(commands, dry_run=args.dry_run)

    print("\nTo analyze results, check W&B dashboard or use:")
    print("  python scripts/detect_plateau.py --log_dir logs/lr_sweep_*")


if __name__ == "__main__":
    main()
