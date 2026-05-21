import argparse
import gymnasium as gym
import numpy as np
import torch
from rollout import CollectTrajs
from tqdm import tqdm
from pathlib import Path
import hard_stable


def rollout_expert(env_name, expert_path, max_timesteps, seed, deterministic=True):
    """
    Roll out one trajectory from the expert policy.
    """
    traj = CollectTrajs(
        env_name,
        expert_path,
        max_timesteps,
        num_trajectories=1,
        deterministic=deterministic,
        seed=seed
    )[0]
    return {
        'obs': np.array(traj['obs']),
        'acts': np.array(traj['acts']),
        'rewards': np.array(traj['rewards'])
    }


def rollout_learned(env_name, learner_model, max_timesteps, seed, chunk_len):
    """
    Roll out one trajectory from the learned policy (assumed on CPU), predicting and applying chunk_len actions.
    """
    # ensure model on CPU
    learner_model = learner_model.cpu()

    if env_name == 'hard_stable':
        # Check if expert model exists
        expert_path = Path('./experts/hard_stable_perturb.pt')
        if expert_path.exists():
            state_dict = torch.load(expert_path)
            env = hard_stable.create_gym_environment(d=4, pair_first=True, pytorch_seed=seed, state_dict=state_dict)
        else:
            state_dict = None
            env = hard_stable.create_gym_environment(d=4, pair_first=True, pytorch_seed=seed)
            torch.save(env.perturbation_model.state_dict(), './experts/hard_stable_perturb.pt')
    else:
        env = gym.make(env_name)
        obs, info = env.reset(seed=seed)

    obs, info = env.reset(seed=seed)
    traj = {'obs': [], 'acts': [], 'rewards': []}
    done = False
    t = 0

    while t < max_timesteps and not done:
        traj['obs'].append(obs.copy())

        # predict a chunk of actions on CPU
        o_tensor = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)  # on CPU
        with torch.no_grad():
            a_flat = learner_model(o_tensor).numpy().flatten()

        # reshape to (chunk_len, act_dim)
        a_chunk = a_flat.reshape(chunk_len, -1)

        # apply each action in the chunk sequentially
        for a in a_chunk:
            if t >= max_timesteps or done:
                break
            traj['acts'].append(a)
            obs, reward, done, trunc, info = env.step(a)
            traj['rewards'].append(reward)
            t += 1
        if done:
            break

    env.close()
    return {
        'obs': np.array(traj['obs']),
        'acts': np.array(traj['acts']),
        'rewards': np.array(traj['rewards'])
    }


def evaluate(env_name, expert_path, learner_model,
             max_timesteps, num_traj, chunk_len, device='cpu', rng=None, store_instance_reward=True):
    """
    Run num_traj paired rollouts (expert vs learner) and compute stats.
    """
    learner_model.eval()
    learner_model = learner_model.cpu()
    # sample expert to get dims using RNG
    seed0 = int(rng.integers(0, 2**32, dtype='int'))
    sample_ex = rollout_expert(env_name, expert_path, max_timesteps, seed=seed0)
    T = sample_ex['acts'].shape[0]
    obs_dim = sample_ex['obs'].shape[1]
    act_dim = sample_ex['acts'].shape[1]  # This is the base action dimension

    # Load the model from file
    # if isinstance(learner_model, str):
    #     model = MLP(obs_dim, act_dim, chunk_len)
    #     model.load_state_dict(torch.load(learner_model, map_location='cpu'))
    #     model.eval()
    #     learner_model = model

    # seed1 = int(rng.integers(0, 2**32, dtype='int'))
    with torch.no_grad():
        sample_le = rollout_learned(env_name, learner_model, max_timesteps, seed=seed0, chunk_len=chunk_len)
    # The learned model outputs chunk_len actions at once, but we store them sequentially
    assert sample_le['acts'].shape[1] == act_dim, "Learned model output shape mismatch"

    # Initialize arrays with NaN to handle variable length trajectories
    imitation = np.full((num_traj, T), np.nan)
    traj_err  = np.full((num_traj, T), np.nan)
    cum_rewards_ex = np.full((num_traj, T), np.nan)  
    cum_rewards_le = np.full((num_traj, T), np.nan)

    if store_instance_reward:
        print("Storing per-timestep rewards")
        inst_rewards_ex = np.full((num_traj, T), np.nan)
        inst_rewards_le = np.full((num_traj, T), np.nan)
    for i in tqdm(range(num_traj), desc="Evaluating learned policy", leave=True, position=0):
        seed = int(rng.integers(0, 2**32, dtype='int'))
        ex = rollout_expert(env_name, expert_path, max_timesteps, seed=seed)
        with torch.no_grad():
            le = rollout_learned(env_name, learner_model, max_timesteps, seed=seed, chunk_len=chunk_len)

        # Get the minimum length between expert and learned trajectories
        L = min(ex['acts'].shape[0], le['acts'].shape[0], T)
        
        # Only compute metrics for the overlapping portion
        if L > 0:  # Only proceed if there's any overlap
            # Ensure we're comparing the same number of observations
            obs_L = min(ex['obs'].shape[0], le['obs'].shape[0], L)
            def imit_err(expert_obs, expert_acts, learner, chunk_len):
                """Compute imitation error by evaluating learned policy on expert observations"""
                T = len(expert_obs)
                errors = np.zeros(T)
                with torch.no_grad():
                    for t in range(0, T, chunk_len):
                        # Get chunk_len predictions from learner for this observation
                        obs_tensor = torch.FloatTensor(expert_obs[t]).unsqueeze(0)
                        pred_acts = learner(obs_tensor).squeeze().numpy()
                        # Compare only the actions that have corresponding expert actions
                        chunk_size = min(chunk_len, T-t)
                        # Reshape pred_acts to match expert_acts shape
                        pred_acts_reshaped = pred_acts.reshape(-1, expert_acts.shape[1])
                        errors[t:t+chunk_size] = np.sum((expert_acts[t:t+chunk_size] - pred_acts_reshaped[:chunk_size])**2, axis=1)
                return errors
            
            imitation[i, :L] = imit_err(ex['obs'][:L], ex['acts'][:L], learner_model, chunk_len)
            traj_err[i, :obs_L] = np.sum((ex['obs'][:obs_L] - le['obs'][:obs_L])**2, axis=1)
            
            # Compute cumulative rewards
            cum_rewards_ex[i, :L] = np.cumsum(ex['rewards'][:L])
            cum_rewards_le[i, :L] = np.cumsum(le['rewards'][:L])
            if store_instance_reward:
                inst_rewards_ex[i, :L] = ex['rewards'][:L]
                inst_rewards_le[i, :L] = le['rewards'][:L]

    def stats(arr):
        # Compute stats only over non-NaN values
        valid_mask = ~np.isnan(arr)
        if not np.any(valid_mask):
            return np.zeros_like(arr[0]), np.zeros_like(arr[0]), np.zeros_like(arr[0])
        
        # For each timestep, compute stats only over trajectories that reached that far
        med = np.zeros(arr.shape[1])
        p10 = np.zeros(arr.shape[1])
        p90 = np.zeros(arr.shape[1])
        
        for t in range(arr.shape[1]):
            valid_values = arr[valid_mask[:, t], t]
            if len(valid_values) > 0:
                med[t] = np.median(valid_values)
                p10[t] = np.percentile(valid_values, 10)
                p90[t] = np.percentile(valid_values, 90)
        
        return med, p10, p90

    results = {}
    results['imitation_med'], results['imitation_p10'], results['imitation_p90'] = stats(imitation)
    results['traj_med'],      results['traj_p10'],      results['traj_p90']      = stats(traj_err)
    results['reward_ex_med'], results['reward_ex_p10'], results['reward_ex_p90'] = stats(cum_rewards_ex)
    results['reward_le_med'], results['reward_le_p10'], results['reward_le_p90'] = stats(cum_rewards_le)
    
    if store_instance_reward:
        results['reward_ex_inst_med'], results['reward_ex_inst_p10'], results['reward_ex_inst_p90'] = stats(inst_rewards_ex)
        results['reward_le_inst_med'], results['reward_le_inst_p10'], results['reward_le_inst_p90'] = stats(inst_rewards_le)

    # Print final cumulative reward statistics
    final_reward_ex = np.nanmean([row[~np.isnan(row)][-1] if len(row[~np.isnan(row)]) > 0 else np.nan 
                                 for row in cum_rewards_ex])
    final_reward_le = np.nanmean([row[~np.isnan(row)][-1] if len(row[~np.isnan(row)]) > 0 else np.nan 
                                 for row in cum_rewards_le])
    
    print(f"Avg imit error: {np.nanmean(results['imitation_med']):.6f}, \n"
          f"Cumulative norm. reward gap: {(final_reward_ex - final_reward_le)/final_reward_ex:.2f}, \n"
          f"Avg traj err: {np.nanmean(results['traj_med']):.6f}")
    return results

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Evaluate expert vs learned policy metrics.")
    parser.add_argument('--env', type=str, required=True)
    parser.add_argument('--expert', type=str, required=True)
    parser.add_argument('--learner', type=str, required=True)
    parser.add_argument('--max_timesteps', type=int, default=300)
    parser.add_argument('--num_traj', type=int, default=100)
    parser.add_argument('--chunk_len', type=int, default=1)
    parser.add_argument('--device', type=str, default='cpu')
    args = parser.parse_args()

    res = evaluate(
        args.env, args.expert, args.learner,
        args.max_timesteps, args.num_traj,
        args.chunk_len, args.device
    )
    for k, v in res.items():
        print(f"{k}: shape {v.shape}")
    np.savez('eval_results.npz', **res)
    print("Saved results to eval_results.npz")
