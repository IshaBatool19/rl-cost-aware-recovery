"""Evaluate all trained controllers and baselines on the held-out test tasks.

Outputs (results/):
  main.csv            per method x seed x failure-rate summary (RQ1, RQ3, RQ4)
  prices.csv          per method x seed x price-condition summary (RQ2, RQ4)
  actions.csv         recovery-action counts by true failure type (RQ2)
  ablation.csv        PPO ablations (failure-type hidden, no escalation, unpriced)
  pareto.csv          PPO trained with different cost/latency weights (trade-off curve)
"""
import os
import pickle
import copy

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import DQN
from sb3_contrib import MaskablePPO

from env.recovery_env import load_tasks, EnvConfig
from baselines.policies import RandomPolicy, AlwaysRetry, RuleBased, SB3Policy
from experiments.evaluate import run_episodes, summarise

torch.set_num_threads(1)
TAU2 = os.environ.get("TAU2_DIR", "data/tau2-bench")
M = "models"
OUT = "results"
N_EP = 1000
SEEDS = range(5)
P_ALL = [0.05, 0.10, 0.20, 0.30, 0.40]
os.makedirs(OUT, exist_ok=True)
TEST = load_tasks(TAU2)["test"]


def eval_cfg(tag=""):
    cfg = EnvConfig()
    if "noerrtype" in tag:
        cfg.hide_error_type = True
    if "noescalate" in tag:
        cfg.allow_escalate = False
    return cfg


def learned(tag, seed):
    path = f"{M}/{tag}_s{seed}"
    if tag.startswith("dqn"):
        return SB3Policy(DQN.load(path + ".zip"), tag)
    if tag.startswith("bandit"):
        return pickle.load(open(path + ".pkl", "rb"))
    return SB3Policy(MaskablePPO.load(path + ".zip"), tag, masked=True)


NAMES = {"ppo": "PPO (priced)", "dqn": "DQN (priced)", "ppo_unpriced": "PPO (unpriced)",
         "bandit": "Contextual bandit"}


def policies_for_seed(s):
    pols = {"Random": RandomPolicy(s), "Always-retry": AlwaysRetry(), "Rule-based": RuleBased()}
    for tag, name in NAMES.items():
        pols[name] = learned(tag, s)
    return pols


def price_conditions():
    out = {}
    base = EnvConfig()
    out["default"] = base
    c = copy.deepcopy(base); c.prices.escalate_cost *= 0.5; c.prices.escalate_lat *= 0.5
    out["escalation x0.5"] = c
    c = copy.deepcopy(base); c.prices.escalate_cost *= 2; c.prices.escalate_lat *= 2
    out["escalation x2"] = c
    c = copy.deepcopy(base); c.prices.primary_cost *= 3
    out["retry cost x3"] = c
    c = copy.deepcopy(base); c.prices.backup_cost *= 3
    out["backup cost x3"] = c
    return out


def main(only=None):
    main_rows, act_rows, price_rows = [], [], []
    if only == 'pareto':
        return pareto()
    for s in SEEDS:
        pols = policies_for_seed(s)
        for name, pol in pols.items():
            for p in P_ALL:
                df, acts = run_episodes(pol, TEST, EnvConfig(), p, N_EP, seed=1000 + s)
                main_rows.append(dict(method=name, seed=s, p=p, **summarise(df)))
                if p in (0.10, 0.20, 0.40) and not acts.empty:
                    g = acts.groupby(["failure_type", "action"]).size().reset_index(name="count")
                    g["method"], g["seed"], g["p"], g["prices"] = name, s, p, "default"
                    act_rows.append(g)
            for pc, cfg in price_conditions().items():
                if pc == "default":
                    continue
                for p in (0.20, 0.40):
                    df, acts = run_episodes(pol, TEST, cfg, p, N_EP, seed=1000 + s)
                    # reward is recomputed with the evaluation prices
                    price_rows.append(dict(method=name, seed=s, p=p, prices=pc, **summarise(df)))
                    if not acts.empty:
                        g = acts.groupby(["failure_type", "action"]).size().reset_index(name="count")
                        g["method"], g["seed"], g["p"], g["prices"] = name, s, p, pc
                        act_rows.append(g)
        print("seed", s, "done", flush=True)
    pd.DataFrame(main_rows).to_csv(f"{OUT}/main.csv", index=False)
    pd.DataFrame(price_rows).to_csv(f"{OUT}/prices.csv", index=False)
    pd.concat(act_rows).to_csv(f"{OUT}/actions.csv", index=False)

    # ablations
    rows = []
    for tag, name in [("ppo", "PPO (full)"), ("ppo_noerrtype", "PPO without failure type"),
                      ("ppo_noescalate", "PPO without escalation"), ("ppo_unpriced", "PPO without prices")]:
        for s in SEEDS:
            pol = learned(tag, s)
            for p in (0.10, 0.20, 0.40):
                df, _ = run_episodes(pol, TEST, eval_cfg(tag), p, N_EP, seed=1000 + s)
                rows.append(dict(variant=name, seed=s, p=p, **summarise(df)))
    pd.DataFrame(rows).to_csv(f"{OUT}/ablation.csv", index=False)

    pareto()


def pareto():
    # trade-off curve (wait for the cost-weight sweep models if still training)
    import time
    need = [f"{M}/ppo_lam{x}_s{s}.zip" for x in ('0p25','0p5','2','4') for s in range(3)]
    while not all(os.path.exists(f) for f in need):
        time.sleep(30)
    rows = []
    for scale, tag in [(0.0, "ppo_unpriced"), (0.25, "ppo_lam0p25"), (0.5, "ppo_lam0p5"),
                       (1.0, "ppo"), (2.0, "ppo_lam2"), (4.0, "ppo_lam4")]:
        for s in range(3):
            pol = learned(tag, s)
            for p in (0.20, 0.40):
                df, _ = run_episodes(pol, TEST, EnvConfig(), p, N_EP, seed=1000 + s)
                rows.append(dict(lam_scale=scale, seed=s, p=p, **summarise(df)))
    for name, pol in [("Always-retry", AlwaysRetry()), ("Rule-based", RuleBased())]:
        for s in range(3):
            for p in (0.20, 0.40):
                df, _ = run_episodes(pol, TEST, EnvConfig(), p, N_EP, seed=1000 + s)
                rows.append(dict(lam_scale=np.nan, baseline=name, seed=s, p=p, **summarise(df)))
    pd.DataFrame(rows).to_csv(f"{OUT}/pareto.csv", index=False)
    print("all evaluations written to", OUT)


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else None)
