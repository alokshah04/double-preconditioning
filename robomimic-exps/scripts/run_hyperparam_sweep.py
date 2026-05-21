#!/usr/bin/env python
"""
Hyperparameter sweep for LR tuning on transport_mh_image (or any task).
Runs both baseline AdamW and preconditioned AdamW.

Usage:
    python scripts/run_hyperparam_sweep.py --task transport_mh_image --device cuda:0
    python scripts/run_hyperparam_sweep.py --task transport_mh_image --device cuda:0 --dry-run
    python scripts/run_hyperparam_sweep.py --task transport_mh_image --device cuda:0 --optimizer precond
    python scripts/run_hyperparam_sweep.py --task transport_mh_image --device cuda:0 --quick
"""

import argparse
import itertools
import subprocess
import sys
from pathlib import Path


# LR grid — covers a wide range for both adam and precond adam
LR_GRID = [3e-4, 1e-3]

# Smaller grid for quick testing
LR_GRID_QUICK = [1e-4, 3e-4, 1e-3]

# Sweep training settings: 20k steps, cosine decay, eval at 10k and 20k
GRADIENT_STEPS = 20000
EVAL_FREQ = 10000
BATCH_SIZE = 256


def generate_commands(task, seed, lr_grid, optimizer, device):
    """Generate training commands for LR sweep."""
    commands = []

    for lr in lr_grid:
        if optimizer == "precond":
            opt_args = [
                "optimization=precond",
                f"optimization.lr={lr}",
                "optimization.use_lr_scheduler=true",
                f"optimization.lr_cosine_T_max={GRADIENT_STEPS}",
                "optimization.lr_T_mult=1",
                "optimization.lr_eta_min_ratio=0.0",
            ]
            opt_tag = "precond"
        else:  # adamw baseline
            opt_args = [
                f"optimization.lr={lr}",
                "optimization.use_lr_scheduler=true",
                f"optimization.lr_cosine_T_max={GRADIENT_STEPS}",
                "optimization.lr_T_mult=1",
                "optimization.lr_eta_min_ratio=0.0",
            ]
            opt_tag = "base"

        exp_name = f"sweep_{task}_{opt_tag}_lr{lr}_s{seed}"

        cmd = [
            "uv", "run", "examples/train_robomimic.py",
            f"task={task}",
            f"network=chiunet",
            f"optimization.seed={seed}",
            f"optimization.gradient_steps={GRADIENT_STEPS}",
            f"optimization.batch_size={BATCH_SIZE}",
            f"optimization.device={device}",
            "optimization.auto_resume=false",
            f"log.eval_freq={EVAL_FREQ}",
            "log.eval_episodes=100",
            "log.wandb_mode=online",
            f"log.exp_name={exp_name}",
        ] + opt_args

        commands.append({
            "cmd": cmd,
            "lr": lr,
            "optimizer": optimizer,
            "exp_name": exp_name,
        })

    return commands


def run_sweep(commands, dry_run=False):
    """Run the hyperparameter sweep sequentially."""
    print(f"\n{'='*80}")
    print(f"Starting LR sweep: {len(commands)} experiments")
    print(f"{'='*80}\n")

    if dry_run:
        print("DRY RUN - Commands that would be executed:\n")
        for i, item in enumerate(commands, 1):
            print(f"--- Experiment {i}/{len(commands)}: {item['exp_name']} ---")
            print(" ".join(item["cmd"]))
            print()
        return

    failed = []
    successful = []

    for i, item in enumerate(commands, 1):
        print(f"\n{'='*80}")
        print(f"Experiment {i}/{len(commands)}: {item['exp_name']}")
        print(f"lr={item['lr']}, optimizer={item['optimizer']}")
        print(f"{'='*80}\n")

        try:
            result = subprocess.run(
                item["cmd"],
                check=True,
                cwd=Path(__file__).parent.parent,
            )
            if result.returncode == 0:
                successful.append(item["exp_name"])
                print(f"\n✓ Completed: {item['exp_name']}")
            else:
                failed.append((item["exp_name"], "Non-zero return code"))
                print(f"\n✗ Failed: {item['exp_name']}")

        except subprocess.CalledProcessError as e:
            failed.append((item["exp_name"], str(e)))
            print(f"\n✗ Failed with error: {e}")
        except KeyboardInterrupt:
            print("\n\nSweep interrupted!")
            break

    print(f"\n{'='*80}")
    print("SWEEP SUMMARY")
    print(f"{'='*80}")
    print(f"Total: {len(commands)} | Successful: {len(successful)} | Failed: {len(failed)}")
    if successful:
        print("\n✓ Successful:")
        for name in successful:
            print(f"  - {name}")
    if failed:
        print("\n✗ Failed:")
        for name, error in failed:
            print(f"  - {name}: {error}")


def main():
    parser = argparse.ArgumentParser(description="LR sweep for AdamW and preconditioned AdamW")
    parser.add_argument("--task", type=str, default="transport_mh_image")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument(
        "--optimizer",
        type=str,
        default="both",
        choices=["both", "base", "precond"],
        help="Which optimizer to sweep: both, base (AdamW), or precond (AdamW + preconditioner)",
    )
    parser.add_argument("--quick", action="store_true", help="Use smaller LR grid")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing")

    args = parser.parse_args()

    lr_grid = LR_GRID_QUICK if args.quick else LR_GRID

    optimizers = ["base", "precond"] if args.optimizer == "both" else [args.optimizer]

    all_commands = []
    for opt in optimizers:
        all_commands += generate_commands(args.task, args.seed, lr_grid, opt, args.device)

    print(f"\nConfiguration:")
    print(f"  Task:       {args.task}")
    print(f"  Seed:       {args.seed}")
    print(f"  Device:     {args.device}")
    print(f"  Optimizer:  {args.optimizer}")
    print(f"  LR grid:    {lr_grid}")
    print(f"  Steps:      {GRADIENT_STEPS} (eval every {EVAL_FREQ})")
    print(f"  Experiments: {len(all_commands)}")

    run_sweep(all_commands, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
