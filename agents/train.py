"""Train recovery controllers (DQN, Maskable PPO, contextual bandit).

Usage: python -m agents.train --algo ppo --seed 0 --steps 150000 --tag ppo
       optional: --lam-scale 0   (unpriced)  --hide-error  --no-escalate
       v2 (improved): --v2          price- and time-aware state, random prices, mixed settings
                      --mix-only    same training data as v2 but the original state (ablation)
"""
import argparse
import json
import os
import pickle
import time

import numpy as np
import torch

from env.recovery_env import RecoveryEnv, RecoverySim, EnvConfig, load_tasks
from baselines.policies import BanditPolicy

TAU2 = os.environ.get("TAU2_DIR", "data/tau2-bench")


def make_cfg(lam_scale=1.0, hide_error=False, no_escalate=False, v2=False, mix_only=False):
    cfg = EnvConfig()
    if v2 or mix_only:
        cfg.mix_realistic = 0.5        # half of the episodes: 60 s deadline + endless outages
        cfg.randomize_prices = True    # new prices in every episode
        cfg.price_obs = v2             # only v2 sees prices and time left
    cfg.lam_cost *= lam_scale
    cfg.lam_lat *= lam_scale
    cfg.hide_error_type = hide_error
    cfg.allow_escalate = not no_escalate
    return cfg


def train_bandit(tasks, cfg, seed, episodes):
    pol = BanditPolicy(eps=0.1, seed=seed)
    sim = RecoverySim(tasks, cfg, np.random.default_rng(seed))
    for _ in range(episodes):
        need = sim.start()
        while need:
            ctx = pol.context(sim)
            a = pol(sim)
            c0, l0 = sim.cost, sim.lat
            i0 = sim.i
            need, done = sim.act(a)
            # immediate reward: cost/latency of this action (+ outcome if episode ended,
            # + bonus when the failed call was resolved)
            r = -(cfg.lam_cost * (sim.cost - c0) + cfg.lam_lat * (sim.lat - l0))
            if done:
                r += {"success": cfg.r_done, "escalated": cfg.r_esc}.get(sim.outcome, 0.0)
            elif sim.i > i0:
                r += 0.5          # current call resolved, task continues
            pol.update(ctx, a, r)
            if done:
                break
    pol.greedy = True
    return pol


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=["dqn", "ppo", "bandit"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=150_000)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--lam-scale", type=float, default=1.0)
    ap.add_argument("--hide-error", action="store_true")
    ap.add_argument("--no-escalate", action="store_true")
    ap.add_argument("--v2", action="store_true")
    ap.add_argument("--mix-only", action="store_true")
    ap.add_argument("--out", default="models")
    a = ap.parse_args()

    torch.set_num_threads(1)
    tasks = load_tasks(TAU2)["train"]
    cfg = make_cfg(a.lam_scale, a.hide_error, a.no_escalate, a.v2, a.mix_only)
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"{a.tag}_s{a.seed}")
    t0 = time.time()

    if a.algo == "bandit":
        pol = train_bandit(tasks, cfg, a.seed, episodes=a.steps)
        pickle.dump(pol, open(path + ".pkl", "wb"))
    else:
        from stable_baselines3.common.monitor import Monitor
        env = Monitor(RecoveryEnv(tasks, cfg, seed=a.seed), filename=path + "_monitor")
        if a.algo == "dqn":
            from stable_baselines3 import DQN
            model = DQN("MlpPolicy", env, learning_rate=5e-4, buffer_size=100_000,
                        learning_starts=2_000, batch_size=128, gamma=0.99,
                        exploration_fraction=0.3, exploration_final_eps=0.05,
                        target_update_interval=1_000, train_freq=4,
                        policy_kwargs=dict(net_arch=[64, 64]), seed=a.seed, verbose=0)
        else:
            from sb3_contrib import MaskablePPO
            model = MaskablePPO("MlpPolicy", env, learning_rate=3e-4, n_steps=2048,
                                batch_size=256, n_epochs=10, gamma=0.99, gae_lambda=0.95,
                                ent_coef=0.01, clip_range=0.2,
                                policy_kwargs=dict(net_arch=[64, 64]), seed=a.seed, verbose=0)
        model.learn(total_timesteps=a.steps)
        model.save(path + ".zip")

    meta = dict(vars(a), seconds=round(time.time() - t0, 1),
                lam_cost=cfg.lam_cost, lam_lat=cfg.lam_lat)
    json.dump(meta, open(path + "_meta.json", "w"), indent=1)
    print(f"done {path} in {meta['seconds']}s")


if __name__ == "__main__":
    main()
