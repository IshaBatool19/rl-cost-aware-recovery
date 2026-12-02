"""Evaluate the improved controller (v2) against the original controller (v1) and baselines.

Settings
  original   : the setting of the first study (no deadline, outages always end)
  realistic  : 60-second deadline per request and 30% of outages never end
Price conditions (failure rate 20%): default, escalation x0.5, escalation x2,
  retry cost x3, backup cost x3 - in both settings.

Outputs (results/): v2_main.csv, v2_actions.csv
"""
import copy

import pandas as pd

from env.recovery_env import EnvConfig, realistic
from baselines.policies import AlwaysRetry, RuleBased
from experiments.evaluate import run_episodes, summarise
from experiments.run_all import learned, TEST, OUT, N_EP, SEEDS

METHODS = [("PPO v1 (original)", "ppo", False), ("PPO v2 (improved)", "ppo_v2", True),
           ("PPO v2 without new state", "ppo_mix", False), ("Contextual bandit", "bandit", False),
           ("Rule-based", None, False), ("Always-retry", None, False)]


def prices(base, name):
    c = copy.deepcopy(base)
    if name == "escalation x0.5":
        c.prices.escalate_cost *= 0.5; c.prices.escalate_lat *= 0.5
    elif name == "escalation x2":
        c.prices.escalate_cost *= 2; c.prices.escalate_lat *= 2
    elif name == "retry cost x3":
        c.prices.primary_cost *= 3
    elif name == "backup cost x3":
        c.prices.backup_cost *= 3
    return c


def conditions():
    for setting, base in [("original", EnvConfig()), ("realistic", realistic())]:
        for p in (0.10, 0.20, 0.40):
            yield setting, p, "default", base
        for pc in ("escalation x0.5", "escalation x2", "retry cost x3", "backup cost x3"):
            yield setting, 0.20, pc, prices(base, pc)


def main():
    rows, acts = [], []
    for s in SEEDS:
        pols = []
        for name, tag, v2 in METHODS:
            if tag is None:
                pols.append((name, RuleBased() if name == "Rule-based" else AlwaysRetry(), v2))
            else:
                pols.append((name, learned(tag, s), v2))
        for setting, p, pc, cfg in conditions():
            for name, pol, v2 in pols:
                c = copy.deepcopy(cfg)
                c.price_obs = v2
                df, ac = run_episodes(pol, TEST, c, p, N_EP, seed=1000 + s)
                rows.append(dict(method=name, seed=s, setting=setting, p=p, prices=pc, **summarise(df)))
                g = ac.groupby(["failure_type", "action"]).size().reset_index(name="n")
                g["method"], g["seed"], g["setting"], g["p"], g["prices"] = name, s, setting, p, pc
                acts.append(g)
        print("seed", s, "done", flush=True)
    pd.DataFrame(rows).to_csv(f"{OUT}/v2_main.csv", index=False)
    pd.concat(acts).to_csv(f"{OUT}/v2_actions.csv", index=False)
    print("v2 evaluation written to", OUT)


if __name__ == "__main__":
    main()
