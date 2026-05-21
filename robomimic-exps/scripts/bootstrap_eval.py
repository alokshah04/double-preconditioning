"""Bootstrap evaluation script for comparing optimizer checkpoints.

Loads multiple checkpoints (one per seed), runs 100 rollouts each, pools
the binary success outcomes, then bootstraps to compute robust statistics.

Usage:
    python scripts/bootstrap_eval.py \
        --checkpoints checkpoints/tool_hang_ph_image_chiunet_custom_seed42_success81.pt \
                      checkpoints/tool_hang_ph_image_chiunet_custom_seed43_success75.pt \
                      checkpoints/tool_hang_ph_image_chiunet_custom_seed44_success78.pt \
        --label "custom_precond" \
        --device cuda:0

    # Compare two groups:
    python scripts/bootstrap_eval.py \
        --checkpoints checkpoints/tool_hang_ph_image_chiunet_custom_seed42_success81.pt \
                      checkpoints/tool_hang_ph_image_chiunet_custom_seed43_success75.pt \
                      checkpoints/tool_hang_ph_image_chiunet_custom_seed44_success78.pt \
        --label "custom_precond" \
        --compare_checkpoints checkpoints/tool_hang_ph_image_chiunet_base_seed42_success70.pt \
                              checkpoints/tool_hang_ph_image_chiunet_base_seed43_success64.pt \
                              checkpoints/tool_hang_ph_image_chiunet_base_seed44_success67.pt \
        --compare_label "base_adam" \
        --device cuda:0
"""

import argparse
import os
import sys
import time

import numpy as np
import torch
from tqdm import tqdm

# Set MuJoCo rendering backend before importing robomimic/mujoco modules
os.environ["MUJOCO_GL"] = "egl"

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mip.agent import TrainingAgent
from mip.config import Config, NetworkConfig, OptimizationConfig, TaskConfig, LogConfig
from mip.datasets.robomimic_dataset import make_dataset
from mip.envs.robomimic.robomimic_env import make_vec_env
from mip.samplers import get_default_step_list
from mip.torch_utils import limit_threads, set_seed



TASK_CONFIGS = {
    "tool_hang_ph_image": dict(
        env_name="tool_hang",
        obs_type="image",
        env_type="ph",
        abs_action=True,
        dataset_repo="ChaoyiPan/mip-dataset",
        dataset_filename="robomimic/tool_hang/ph/image.hdf5",
        max_episode_steps=700,
        render_obs_key="sideview_image",
        horizon=10,
        act_dim=10,
        obs_steps=2,
        act_steps=8,
        num_envs=4,
        shape_meta={
            "action": {"shape": [10]},
            "obs": {
                "sideview_image": {"shape": [3, 84, 84], "type": "rgb"},
                "robot0_eye_in_hand_image": {"shape": [3, 84, 84], "type": "rgb"},
                "robot0_eef_pos": {"shape": [3], "type": "low_dim"},
                "robot0_eef_quat": {"shape": [4], "type": "low_dim"},
                "robot0_gripper_qpos": {"shape": [2], "type": "low_dim"},
            },
        },
        rgb_model="resnet18",
        resize_shape=None,
        crop_shape=[76, 76],
        random_crop=True,
        use_group_norm=True,
        use_seq=True,
    ),
    "transport_mh_image": dict(
        env_name="transport",
        obs_type="image",
        env_type="mh",
        abs_action=True,
        dataset_repo="ChaoyiPan/mip-dataset",
        dataset_filename="robomimic/transport/mh/image.hdf5",
        max_episode_steps=700,
        render_obs_key="shouldercamera0_image",
        horizon=10,
        act_dim=20,
        obs_steps=2,
        act_steps=8,
        num_envs=4,
        shape_meta={
            "action": {"shape": [20]},
            "obs": {
                "shouldercamera0_image": {"shape": [3, 84, 84], "type": "rgb"},
                "shouldercamera1_image": {"shape": [3, 84, 84], "type": "rgb"},
                "robot0_eye_in_hand_image": {"shape": [3, 84, 84], "type": "rgb"},
                "robot1_eye_in_hand_image": {"shape": [3, 84, 84], "type": "rgb"},
                "robot0_eef_pos": {"shape": [3], "type": "low_dim"},
                "robot0_eef_quat": {"shape": [4], "type": "low_dim"},
                "robot0_gripper_qpos": {"shape": [2], "type": "low_dim"},
                "robot1_eef_pos": {"shape": [3], "type": "low_dim"},
                "robot1_eef_quat": {"shape": [4], "type": "low_dim"},
                "robot1_gripper_qpos": {"shape": [2], "type": "low_dim"},
            },
        },
        rgb_model="resnet18",
        resize_shape=None,
        crop_shape=[76, 76],
        random_crop=True,
        use_group_norm=True,
        use_seq=True,
    ),
}


def make_chiunet_config(task_name: str, device: str, seed: int = 0) -> Config:
    """Build the config for a given task + chiunet."""
    task_kwargs = TASK_CONFIGS[task_name]
    task = TaskConfig(**task_kwargs)
    network = NetworkConfig(
        network_type="chiunet",
        emb_dim=256,
        num_layers=6,
        dropout=0.0,
        timestep_emb_dim=128,
        model_dim=128,
        kernel_size=5,
        cond_predict_scale=True,
        obs_as_global_cond=True,
        dim_mult=[1, 2, 2],
        timestep_emb_type="positional",
    )
    optimization = OptimizationConfig(
        seed=seed,
        device=device,
        loss_type="flow",
        num_steps=1,
        sample_mode="zero",
        batch_size=256,
        gradient_steps=300000,
        use_compile=False,
        compile_mode=None,
    )
    log = LogConfig(
        log_dir="logs",
        wandb_mode="disabled",
        project="bootstrap_eval",
        group="eval",
        exp_name="bootstrap_eval",
        eval_episodes=100,
        eval_freq=999999999,
        save_freq=999999999,
        save_video=False,
    )
    return Config(optimization=optimization, network=network, task=task, log=log)


# Keep backward-compatible alias
def make_tool_hang_image_chiunet_config(device: str, seed: int = 0) -> Config:
    return make_chiunet_config("tool_hang_ph_image", device, seed)


def run_rollouts(config: Config, envs, dataset, agent, num_steps: int = 9) -> np.ndarray:
    """Verbatim copy of eval() from train_robomimic.py, returning raw episode_success.

    The only change from the original: returns episode_success (list of lists of 0/1)
    instead of computing np.nanmean. Everything else is identical line-for-line.
    """
    episode_rewards = []
    episode_steps = []
    episode_success = []

    n_batches = config.log.eval_episodes // config.task.num_envs
    pbar = tqdm(total=n_batches, desc="  rollouts", unit="batch", leave=False,
                bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]")

    for i in range(config.log.eval_episodes // config.task.num_envs):
        ep_reward = [0.0] * config.task.num_envs
        obs, _ = envs.reset()
        t = 0

        while t < config.task.max_episode_steps:
            if config.task.obs_type == "state":
                obs = obs.astype(np.float32)
                obs = dataset.normalizer["obs"]["state"].normalize(obs)
                obs = torch.tensor(obs, device=config.optimization.device, dtype=torch.float32)
                obs = {"state": obs}
            else:
                obs_raw = obs
                obs = {}
                for k in obs_raw:
                    obs[k] = obs_raw[k].astype(np.float32)
                    obs[k] = dataset.normalizer["obs"][k].normalize(obs[k])
                    obs[k] = torch.tensor(obs[k], device=config.optimization.device, dtype=torch.float32)

            act_0 = torch.randn(
                (config.task.num_envs, config.task.horizon, config.task.act_dim),
                device=config.optimization.device,
            )

            act_normed = agent.sample(act_0=act_0, obs=obs, num_steps=num_steps, use_ema=True)
            act_normed = act_normed.detach().to("cpu").numpy()
            act = dataset.normalizer["action"].unnormalize(act_normed)

            start = config.task.obs_steps - 1
            end = start + config.task.act_steps
            act = act[:, start:end, :]

            if config.task.abs_action and config.task.env_name in [
                "can", "lift", "square", "tool_hang", "transport",
            ]:
                act = dataset.undo_transform_action(act)

            obs, reward, terminated, truncated, info = envs.step(act)
            _ = terminated | truncated
            ep_reward += reward
            t += config.task.act_steps

        success = [1.0 if s > 0 else 0.0 for s in ep_reward]
        episode_rewards.append(ep_reward)
        episode_steps.append(t)
        episode_success.append(success)

        running_sr = np.nanmean(episode_success)
        pbar.set_postfix(sr=f"{running_sr*100:.1f}%")
        pbar.update(1)

    pbar.close()
    return episode_success  # list of lists, matches original structure

def bootstrap_stats(outcomes: np.ndarray, n_bootstrap: int = 10000, sample_size: int = 100,
                    quantiles: tuple = (0.10, 0.50, 0.90)) -> dict:
    """Bootstrap the success rate distribution.

    Args:
        outcomes: Binary array of shape (N,) — the pooled outcomes across seeds.
        n_bootstrap: Number of bootstrap samples.
        sample_size: How many trajectories to sample per bootstrap draw (without replacement).
        quantiles: Which quantiles to compute.

    Returns:
        dict with keys: mean, std, quantiles (dict q -> value), raw_samples.
    """
    assert len(outcomes) >= sample_size, (
        f"Need at least {sample_size} outcomes, got {len(outcomes)}"
    )
    rng = np.random.default_rng(seed=42)
    boot_rates = np.array([
        outcomes[rng.choice(len(outcomes), size=sample_size, replace=False)].mean()
        for _ in tqdm(range(n_bootstrap), desc="  bootstrapping", unit="sample", leave=False)
    ])
    return {
        "mean": float(boot_rates.mean()),
        "std": float(boot_rates.std()),
        "quantiles": {q: float(np.quantile(boot_rates, q)) for q in quantiles},
        "raw_samples": boot_rates,
        "n_outcomes": len(outcomes),
        "n_bootstrap": n_bootstrap,
        "sample_size": sample_size,
    }


def eval_checkpoints(checkpoint_paths: list[str], seeds: list[int], label: str, device: str,
                     num_steps: int = 9, n_bootstrap: int = 10000,
                     task_name: str = "tool_hang_ph_image") -> dict:
    """Load each checkpoint, run rollouts, pool outcomes, return bootstrap stats."""
    assert len(checkpoint_paths) == len(seeds), "Must provide one seed per checkpoint"
    all_outcomes = []

    # Load dataset once — it's the same for all checkpoints (same task)
    print(f"[{label}] Loading dataset (once for all checkpoints)...")
    base_config = make_chiunet_config(task_name, device=device, seed=seeds[0])
    base_config.task.horizon = int(2 ** np.ceil(np.log2(base_config.task.horizon)))
    base_config.task.obs_dim = base_config.network.emb_dim
    dataset = make_dataset(base_config.task)
    print(f"[{label}] Dataset loaded.")

    ckpt_pbar = tqdm(zip(checkpoint_paths, seeds), total=len(checkpoint_paths),
                     desc=f"[{label}] checkpoints", unit="ckpt")
    for ckpt_path, seed in ckpt_pbar:
        ckpt_pbar.set_description(f"[{label}] {os.path.basename(ckpt_path)}")

        config = make_chiunet_config(task_name, device=device, seed=seed)
        set_seed(seed)
        limit_threads(1)
        config.task.horizon = int(2 ** np.ceil(np.log2(config.task.horizon)))
        config.task.obs_dim = config.network.emb_dim

        envs = make_vec_env(config.task, seed=seed)

        agent = TrainingAgent(config)
        agent.eval()  # set eval mode BEFORE load so __compile__ inside load uses center crop
        agent.load(ckpt_path, load_optimizer=False)
        agent.eval()  # set again after load/recompile to be safe

        episode_success = run_rollouts(config, envs, dataset, agent, num_steps=num_steps)
        raw_sr = float(np.nanmean(episode_success))
        ckpt_pbar.write(f"  -> {os.path.basename(ckpt_path)}: {raw_sr*100:.1f}%")
        # Flatten: each inner list has num_envs entries (one per parallel env)
        all_outcomes.extend([s for batch in episode_success for s in batch])

        envs.close()
        del agent, envs

    del dataset
    ckpt_pbar.close()
    pooled = np.array(all_outcomes, dtype=np.float32)
    print(f"\n[{label}] Pooled {len(pooled)} outcomes across {len(checkpoint_paths)} seeds")
    print(f"[{label}] Overall raw success rate: {pooled.mean()*100:.1f}%")

    stats = bootstrap_stats(pooled, n_bootstrap=n_bootstrap)
    return stats


def print_stats(label: str, stats: dict, quantiles: tuple = (0.10, 0.50, 0.90)):
    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"{'='*60}")
    print(f"  N outcomes pooled : {stats['n_outcomes']}")
    print(f"  Bootstrap samples : {stats['n_bootstrap']}")
    print(f"  Sample size/draw  : {stats['sample_size']}")
    print(f"  Mean              : {stats['mean']*100:.2f}%")
    print(f"  Std               : {stats['std']*100:.2f}%")
    print(f"  Mean ± 1σ         : [{(stats['mean']-stats['std'])*100:.2f}%, {(stats['mean']+stats['std'])*100:.2f}%]")
    for q, v in stats["quantiles"].items():
        print(f"  p{int(q*100):2d}              : {v*100:.2f}%")
    print(f"{'='*60}")


def main():
    parser = argparse.ArgumentParser(description="Bootstrap evaluation of checkpoints")
    parser.add_argument("--task", default="tool_hang_ph_image",
                        choices=list(TASK_CONFIGS.keys()),
                        help="Task config to use for eval environments")
    parser.add_argument("--checkpoints", nargs="+", required=True,
                        help="Checkpoint paths for primary group (one per seed)")
    parser.add_argument("--seeds", nargs="+", type=int, required=True,
                        help="Training seeds matching each checkpoint (e.g. 42 43 44)")
    parser.add_argument("--label", default="group_A", help="Label for primary group")
    parser.add_argument("--compare_checkpoints", nargs="+", default=None,
                        help="Checkpoint paths for comparison group (optional)")
    parser.add_argument("--compare_seeds", nargs="+", type=int, default=None,
                        help="Training seeds for comparison group")
    parser.add_argument("--compare_label", default="group_B", help="Label for comparison group")
    parser.add_argument("--device", default="cuda:0", help="CUDA device")
    parser.add_argument("--num_steps", type=int, default=9, help="NFE for sampling (default: 9)")
    parser.add_argument("--n_bootstrap", type=int, default=10000, help="Bootstrap iterations")
    parser.add_argument("--quantiles", nargs="+", type=float, default=[0.10, 0.50, 0.90],
                        help="Quantiles to compute (default: 0.10 0.50 0.90)")
    parser.add_argument("--save_results", default=None, help="Path to save results as .npz")
    args = parser.parse_args()

    quantiles = tuple(args.quantiles)

    assert len(args.checkpoints) == len(args.seeds), \
        f"--seeds must have same length as --checkpoints (got {len(args.seeds)} vs {len(args.checkpoints)})"

    print(f"\nBootstrap eval: {args.label}")
    print(f"Checkpoints: {args.checkpoints}")
    print(f"Seeds: {args.seeds}")
    print(f"num_steps={args.num_steps}, n_bootstrap={args.n_bootstrap}")

    stats_a = eval_checkpoints(
        args.checkpoints, args.seeds, args.label, args.device,
        num_steps=args.num_steps, n_bootstrap=args.n_bootstrap,
        task_name=args.task,
    )
    # Override quantiles with user-specified ones
    stats_a["quantiles"] = {q: float(np.quantile(stats_a["raw_samples"], q)) for q in quantiles}
    print_stats(args.label, stats_a, quantiles)

    stats_b = None
    if args.compare_checkpoints:
        compare_seeds = args.compare_seeds if args.compare_seeds else args.seeds
        assert len(args.compare_checkpoints) == len(compare_seeds), \
            f"--compare_seeds must match --compare_checkpoints length"
        print(f"\nBootstrap eval: {args.compare_label}")
        print(f"Checkpoints: {args.compare_checkpoints}")
        print(f"Seeds: {compare_seeds}")
        stats_b = eval_checkpoints(
            args.compare_checkpoints, compare_seeds, args.compare_label, args.device,
            num_steps=args.num_steps, n_bootstrap=args.n_bootstrap,
            task_name=args.task,
        )
        stats_b["quantiles"] = {q: float(np.quantile(stats_b["raw_samples"], q)) for q in quantiles}
        print_stats(args.compare_label, stats_b, quantiles)

        # Delta
        delta = stats_a["raw_samples"] - stats_b["raw_samples"]
        print(f"\n{'='*60}")
        print(f"  Delta: {args.label} - {args.compare_label}")
        print(f"{'='*60}")
        print(f"  Mean delta        : {delta.mean()*100:+.2f}%")
        print(f"  Std delta         : {delta.std()*100:.2f}%")
        print(f"  P(A > B)          : {(delta > 0).mean()*100:.1f}%")
        for q in quantiles:
            print(f"  p{int(q*100):2d} delta         : {np.quantile(delta, q)*100:+.2f}%")
        print(f"{'='*60}")

    if args.save_results:
        save_dict = {
            f"{args.label}_raw": stats_a["raw_samples"],
            f"{args.label}_mean": stats_a["mean"],
            f"{args.label}_std": stats_a["std"],
        }
        for q, v in stats_a["quantiles"].items():
            save_dict[f"{args.label}_p{int(q*100)}"] = v
        if stats_b is not None:
            save_dict[f"{args.compare_label}_raw"] = stats_b["raw_samples"]
            save_dict[f"{args.compare_label}_mean"] = stats_b["mean"]
            save_dict[f"{args.compare_label}_std"] = stats_b["std"]
            for q, v in stats_b["quantiles"].items():
                save_dict[f"{args.compare_label}_p{int(q*100)}"] = v
        np.savez(args.save_results, **save_dict)
        print(f"\nResults saved to {args.save_results}")


if __name__ == "__main__":
    main()
         