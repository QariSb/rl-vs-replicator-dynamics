"""
rl_vs_replicator_stats.py

Enhanced script: compares Replicator Dynamics vs REINFORCE across
three tasks (Delayed reward, Deceptive multi-step, POMDP) over multiple
random seeds. Produces mean ± std learning curves (shaded) and saves
results to both a compressed .npz and a JSON summary with final policies.

Usage:
    python rl_vs_replicator_stats.py

Requirements:
    numpy, matplotlib, tqdm (optional)

Outputs:
    - results_rl_replicator.npz  (contains all runs, mean, std for each task)
    - results_summary.json      (readable summary with final averages and policies)

Author: ChatGPT
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt

try:
    from tqdm import trange
except Exception:
    # fallback if tqdm isn't installed
    def trange(x, **k):
        return range(x)

# ---------- Utilities ----------

def softmax(logits):
    ex = np.exp(logits - np.max(logits))
    return ex / ex.sum()


def rolling_mean(x, w=100):
    if len(x) < 2:
        return x
    return np.convolve(x, np.ones(w)/w, mode='same')


# ===============================================================
# TASK IMPLEMENTATIONS (single-run functions)
# Each function returns per-episode reward array and final policy params
# ===============================================================

# 1) Delayed reward
def delayed_reward_run(n_episodes=3000, T=5, n_actions=5, seed=0,
                       lr_rep=0.7, lr_pg=0.4):
    rng = np.random.RandomState(seed)
    target = tuple(range(T))

    # Replicator
    rep_p = np.ones(n_actions)/n_actions
    rep_success = np.zeros(n_episodes)

    # REINFORCE (time-conditioned)
    logits = np.zeros((T, n_actions))
    rein_success = np.zeros(n_episodes)
    baseline = 0.0

    for ep in range(n_episodes):
        # Replicator rollout
        seq = tuple(rng.choice(n_actions, T, p=rep_p))
        r = float(seq == target)
        rep_success[ep] = r

        counts = np.bincount(seq, minlength=n_actions)
        pseudo_r = counts * r
        rep_p = rep_p * np.exp(lr_rep * pseudo_r)
        rep_p = rep_p + 1e-8
        rep_p /= rep_p.sum()

        # REINFORCE rollout
        seq2 = []
        for t in range(T):
            probs = softmax(logits[t])
            a = rng.choice(n_actions, p=probs)
            seq2.append(a)
        r2 = float(tuple(seq2) == target)
        rein_success[ep] = r2

        baseline = 0.99*baseline + 0.01*r2
        adv = r2 - baseline

        for t, a in enumerate(seq2):
            probs = softmax(logits[t])
            grad = -probs
            grad[a] += 1
            logits[t] += lr_pg * adv * grad

    return rep_success, rein_success, rep_p, logits


# 2) Deceptive multi-step
def deceptive_run(n_episodes=3000, n_actions=3, seed=1,
                  lr_rep=0.6, lr_pg=0.2):
    rng = np.random.RandomState(seed)
    rep_p = np.ones(n_actions)/n_actions
    rep_rewards = np.zeros(n_episodes)

    logits = np.zeros((3, n_actions))
    rein_rewards = np.zeros(n_episodes)
    baseline = 0.0

    for ep in range(n_episodes):
        # Replicator
        seq = tuple(rng.choice(n_actions, 3, p=rep_p))
        if seq[0] == 0:
            total_r = 0.6
        elif seq[0] == 1 and seq[1] == 2 and seq[2] == 0:
            total_r = 1.0
        else:
            total_r = 0.0
        rep_rewards[ep] = total_r

        counts = np.bincount(seq, minlength=n_actions)
        pseudo_r = counts * total_r
        rep_p = rep_p * np.exp(lr_rep * pseudo_r)
        rep_p = rep_p + 1e-8
        rep_p /= rep_p.sum()

        # REINFORCE
        seq2 = []
        for t in range(3):
            probs = softmax(logits[t])
            a = rng.choice(n_actions, p=probs)
            seq2.append(a)
        if seq2[0] == 0:
            total_r2 = 0.6
        elif seq2[0] == 1 and seq2[1] == 2 and seq2[2] == 0:
            total_r2 = 1.0
        else:
            total_r2 = 0.0

        rein_rewards[ep] = total_r2
        baseline = 0.99*baseline + 0.01*total_r2
        adv = total_r2 - baseline

        for t, a in enumerate(seq2):
            probs = softmax(logits[t])
            grad = -probs
            grad[a] += 1
            logits[t] += lr_pg * adv * grad

    return rep_rewards, rein_rewards, rep_p, logits


# 3) POMDP
def pomdp_run(n_episodes=3000, cue_prob=0.5, seed=2,
              lr_rep=0.5, lr_pg=0.3, lr_pg_mem=0.25):
    rng = np.random.RandomState(seed)
    rep_p = np.ones(2)/2
    rep_rewards = np.zeros(n_episodes)

    logits = np.zeros(2)  # no memory
    rein_rewards = np.zeros(n_episodes)
    baseline = 0.0

    # contexts: 0=observed S=0, 1=observed S=1, 2=no-cue
    logits_mem = np.zeros((3,2))
    rein_mem_rewards = np.zeros(n_episodes)
    baseline2 = 0.0

    for ep in range(n_episodes):
        S = rng.randint(2)
        cue = rng.rand() < cue_prob

        # Replicator
        a_rep = rng.choice(2, p=rep_p)
        r = float(a_rep == S)
        rep_rewards[ep] = r
        pseudo = np.zeros(2); pseudo[a_rep] = r
        rep_p = rep_p * np.exp(lr_rep * pseudo)
        rep_p += 1e-8
        rep_p /= rep_p.sum()

        # REINFORCE no memory
        probs = softmax(logits)
        a = rng.choice(2, p=probs)
        r2 = float(a == S)
        rein_rewards[ep] = r2
        baseline = 0.99*baseline + 0.01*r2
        adv = r2 - baseline
        grad = -probs; grad[a] += 1
        logits += lr_pg * adv * grad

        # REINFORCE with cue-memory
        ctx = S if cue else 2
        probs2 = softmax(logits_mem[ctx])
        a2 = rng.choice(2, p=probs2)
        r3 = float(a2 == S)
        rein_mem_rewards[ep] = r3
        baseline2 = 0.99*baseline2 + 0.01*r3
        adv2 = r3 - baseline2
        grad2 = -probs2; grad2[a2] += 1
        logits_mem[ctx] += lr_pg_mem * adv2 * grad2

    return rep_rewards, rein_rewards, rein_mem_rewards, rep_p, logits, logits_mem


# ===============================================================
# RUN MULTIPLE SEEDS, AGGREGATE, PLOT, SAVE
# ===============================================================

def run_experiments(n_seeds=10, n_episodes=3000, seeds=None, save_dir="results"):
    if seeds is None:
        seeds = list(range(n_seeds))
    os.makedirs(save_dir, exist_ok=True)

    # Storage arrays: shape (n_seeds, n_episodes)
    delayed_rep_all = np.zeros((len(seeds), n_episodes))
    delayed_reinf_all = np.zeros((len(seeds), n_episodes))
    delayed_rep_final_p = []
    delayed_logits_final = []

    deceptive_rep_all = np.zeros((len(seeds), n_episodes))
    deceptive_reinf_all = np.zeros((len(seeds), n_episodes))
    deceptive_rep_final_p = []
    deceptive_logits_final = []

    pomdp_rep_all = np.zeros((len(seeds), n_episodes))
    pomdp_reinf_all = np.zeros((len(seeds), n_episodes))
    pomdp_rein_mem_all = np.zeros((len(seeds), n_episodes))
    pomdp_rep_final_p = []
    pomdp_logits_final = []
    pomdp_logits_mem_final = []

    for i, s in enumerate(trange(len(seeds))):
        seed = seeds[i]
        print(f"Running seed {seed} ({i+1}/{len(seeds)})")

        # Delayed
        rep1, rein1, rep1_p, logits1 = delayed_reward_run(n_episodes=n_episodes, seed=seed)
        delayed_rep_all[i] = rep1
        delayed_reinf_all[i] = rein1
        delayed_rep_final_p.append(rep1_p.tolist())
        delayed_logits_final.append(np.array(logits1).tolist())

        # Deceptive
        rep2, rein2, rep2_p, logits2 = deceptive_run(n_episodes=n_episodes, seed=seed+100)
        deceptive_rep_all[i] = rep2
        deceptive_reinf_all[i] = rein2
        deceptive_rep_final_p.append(rep2_p.tolist())
        deceptive_logits_final.append(np.array(logits2).tolist())

        # POMDP
        rep3, rein3, rein3_mem, rep3_p, logits3, logits3_mem = pomdp_run(n_episodes=n_episodes, seed=seed+200)
        pomdp_rep_all[i] = rep3
        pomdp_reinf_all[i] = rein3
        pomdp_rein_mem_all[i] = rein3_mem
        pomdp_rep_final_p.append(rep3_p.tolist())
        pomdp_logits_final.append(np.array(logits3).tolist())
        pomdp_logits_mem_final.append(np.array(logits3_mem).tolist())

    # Compute mean & std across seeds
    results = {
        'delayed': {
            'rep_all': delayed_rep_all,
            'rein_all': delayed_reinf_all,
            'rep_mean': delayed_rep_all.mean(axis=0),
            'rep_std': delayed_rep_all.std(axis=0),
            'rein_mean': delayed_reinf_all.mean(axis=0),
            'rein_std': delayed_reinf_all.std(axis=0),
            'rep_final_p': delayed_rep_final_p,
            'rein_logits': delayed_logits_final
        },
        'deceptive': {
            'rep_all': deceptive_rep_all,
            'rein_all': deceptive_reinf_all,
            'rep_mean': deceptive_rep_all.mean(axis=0),
            'rep_std': deceptive_rep_all.std(axis=0),
            'rein_mean': deceptive_reinf_all.mean(axis=0),
            'rein_std': deceptive_reinf_all.std(axis=0),
            'rep_final_p': deceptive_rep_final_p,
            'rein_logits': deceptive_logits_final
        },
        'pomdp': {
            'rep_all': pomdp_rep_all,
            'rein_all': pomdp_reinf_all,
            'rein_mem_all': pomdp_rein_mem_all,
            'rep_mean': pomdp_rep_all.mean(axis=0),
            'rep_std': pomdp_rep_all.std(axis=0),
            'rein_mean': pomdp_reinf_all.mean(axis=0),
            'rein_std': pomdp_reinf_all.std(axis=0),
            'rein_mem_mean': pomdp_rein_mem_all.mean(axis=0),
            'rein_mem_std': pomdp_rein_mem_all.std(axis=0),
            'rep_final_p': pomdp_rep_final_p,
            'rein_logits': pomdp_logits_final,
            'rein_logits_mem': pomdp_logits_mem_final
        }
    }

    # Save compressed .npz (numpy arrays)
    npz_path = os.path.join(save_dir, 'results_rl_replicator.npz')
    np.savez_compressed(
        npz_path,
        delayed_rep_all=results['delayed']['rep_all'],
        delayed_rein_all=results['delayed']['rein_all'],
        delayed_rep_mean=results['delayed']['rep_mean'],
        delayed_rep_std=results['delayed']['rep_std'],
        delayed_rein_mean=results['delayed']['rein_mean'],
        delayed_rein_std=results['delayed']['rein_std'],

        deceptive_rep_all=results['deceptive']['rep_all'],
        deceptive_rein_all=results['deceptive']['rein_all'],
        deceptive_rep_mean=results['deceptive']['rep_mean'],
        deceptive_rep_std=results['deceptive']['rep_std'],
        deceptive_rein_mean=results['deceptive']['rein_mean'],
        deceptive_rein_std=results['deceptive']['rein_std'],

        pomdp_rep_all=results['pomdp']['rep_all'],
        pomdp_rein_all=results['pomdp']['rein_all'],
        pomdp_rein_mem_all=results['pomdp']['rein_mem_all'],
        pomdp_rep_mean=results['pomdp']['rep_mean'],
        pomdp_rep_std=results['pomdp']['rep_std'],
        pomdp_rein_mean=results['pomdp']['rein_mean'],
        pomdp_rein_std=results['pomdp']['rein_std'],
        pomdp_rein_mem_mean=results['pomdp']['rein_mem_mean'],
        pomdp_rein_mem_std=results['pomdp']['rein_mem_std']
    )

    print(f"Saved numeric arrays to {npz_path}")

    # Build JSON summary (convert small arrays to lists to remain human-readable)
    summary = {
        'meta': {
            'n_seeds': len(seeds),
            'n_episodes': n_episodes,
            'seeds': seeds
        },
        'delayed': {
            'rep_mean_last500': float(results['delayed']['rep_mean'][-500:].mean()),
            'rein_mean_last500': float(results['delayed']['rein_mean'][-500:].mean()),
            'rep_final_action_dist_per_seed': delayed_rep_final_p,
            'rein_time_conditioned_logits_per_seed': delayed_logits_final
        },
        'deceptive': {
            'rep_mean_last500': float(results['deceptive']['rep_mean'][-500:].mean()),
            'rein_mean_last500': float(results['deceptive']['rein_mean'][-500:].mean()),
            'rep_final_action_dist_per_seed': deceptive_rep_final_p,
            'rein_logits_per_seed': deceptive_logits_final
        },
        'pomdp': {
            'rep_mean_last500': float(results['pomdp']['rep_mean'][-500:].mean()),
            'rein_mean_last500': float(results['pomdp']['rein_mean'][-500:].mean()),
            'rein_mem_mean_last500': float(results['pomdp']['rein_mem_mean'][-500:].mean()),
            'rep_final_action_dist_per_seed': pomdp_rep_final_p,
            'rein_logits_per_seed': pomdp_logits_final,
            'rein_logits_mem_per_seed': pomdp_logits_mem_final
        }
    }

    json_path = os.path.join(save_dir, 'results_summary.json')
    with open(json_path, 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"Saved JSON summary to {json_path}")

    return results, npz_path, json_path


# Plotting function: single figure with 3 rows
def plot_results(results, n_episodes=3000, smooth_w=100, save_dir='results'):
    x = np.arange(n_episodes)
    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)

    # Delayed
    ax = axes[0]
    ax.plot(x, rolling_mean(results['delayed']['rep_mean'], w=smooth_w), label='Replicator')
    ax.plot(x, rolling_mean(results['delayed']['rein_mean'], w=smooth_w), label='REINFORCE')
    ax.fill_between(x,
                    rolling_mean(results['delayed']['rep_mean'] - results['delayed']['rep_std'], w=smooth_w),
                    rolling_mean(results['delayed']['rep_mean'] + results['delayed']['rep_std'], w=smooth_w),
                    alpha=0.25)
    ax.fill_between(x,
                    rolling_mean(results['delayed']['rein_mean'] - results['delayed']['rein_std'], w=smooth_w),
                    rolling_mean(results['delayed']['rein_mean'] + results['delayed']['rein_std'], w=smooth_w),
                    alpha=0.25)
    ax.set_title('Delayed Reward Task — Mean ±1 std over seeds')
    ax.set_ylabel('Reward')
    ax.legend()

    # Deceptive
    ax = axes[1]
    ax.plot(x, rolling_mean(results['deceptive']['rep_mean'], w=smooth_w), label='Replicator')
    ax.plot(x, rolling_mean(results['deceptive']['rein_mean'], w=smooth_w), label='REINFORCE')
    ax.fill_between(x,
                    rolling_mean(results['deceptive']['rep_mean'] - results['deceptive']['rep_std'], w=smooth_w),
                    rolling_mean(results['deceptive']['rep_mean'] + results['deceptive']['rep_std'], w=smooth_w),
                    alpha=0.25)
    ax.fill_between(x,
                    rolling_mean(results['deceptive']['rein_mean'] - results['deceptive']['rein_std'], w=smooth_w),
                    rolling_mean(results['deceptive']['rein_mean'] + results['deceptive']['rein_std'], w=smooth_w),
                    alpha=0.25)
    ax.set_title('Deceptive Multi-step Task — Mean ±1 std over seeds')
    ax.set_ylabel('Total reward')
    ax.legend()

    # POMDP
    ax = axes[2]
    ax.plot(x, rolling_mean(results['pomdp']['rep_mean'], w=smooth_w), label='Replicator')
    ax.plot(x, rolling_mean(results['pomdp']['rein_mean'], w=smooth_w), label='REINFORCE (no mem)')
    ax.plot(x, rolling_mean(results['pomdp']['rein_mem_mean'], w=smooth_w), label='REINFORCE (with cue)')
    ax.fill_between(x,
                    rolling_mean(results['pomdp']['rep_mean'] - results['pomdp']['rep_std'], w=smooth_w),
                    rolling_mean(results['pomdp']['rep_mean'] + results['pomdp']['rep_std'], w=smooth_w),
                    alpha=0.25)
    ax.fill_between(x,
                    rolling_mean(results['pomdp']['rein_mean'] - results['pomdp']['rein_std'], w=smooth_w),
                    rolling_mean(results['pomdp']['rein_mean'] + results['pomdp']['rein_std'], w=smooth_w),
                    alpha=0.25)
    ax.fill_between(x,
                    rolling_mean(results['pomdp']['rein_mem_mean'] - results['pomdp']['rein_mem_std'], w=smooth_w),
                    rolling_mean(results['pomdp']['rein_mem_mean'] + results['pomdp']['rein_mem_std'], w=smooth_w),
                    alpha=0.25)
    ax.set_title('POMDP Task — Mean ±1 std over seeds')
    ax.set_ylabel('Reward')
    ax.set_xlabel('Episode')
    ax.legend()

    plt.tight_layout()
    png_path = os.path.join(save_dir, 'learning_curves_mean_std.png')
    plt.savefig(png_path, dpi=150)
    print(f"Saved plot to {png_path}")
    plt.show()


# ===============================================================
# MAIN
# ===============================================================
if __name__ == '__main__':
    N_SEEDS = 10
    N_EPISODES = 3000
    SEEDS = list(range(1000, 1000 + N_SEEDS))
    SAVE_DIR = 'results'

    results, npz_path, json_path = run_experiments(n_seeds=N_SEEDS, n_episodes=N_EPISODES,
                                                   seeds=SEEDS, save_dir=SAVE_DIR)

    plot_results(results, n_episodes=N_EPISODES, smooth_w=100, save_dir=SAVE_DIR)

    print('\nDone. Results saved:')
    print(' -', npz_path)
    print(' -', json_path)
