"""Show how the simulator works, step by step, for one customer request.

    python show_episode.py                 # 30% failure rate, first request that has a failure
    python show_episode.py --p 0.4 --seed 7

The same request (same tasks and same first failure) is given to the trained PPO
controller and to the rule-based fallback, so their decisions can be compared.
"""
import argparse

import numpy as np

from baselines.policies import RuleBased
from env.recovery_env import ACTION_NAMES, EnvConfig, RecoverySim
from experiments.run_all import TEST, learned


def run(policy, name, task, p, seed, cfg):
    sim = RecoverySim(TEST, cfg, np.random.default_rng(seed))
    charges = []
    orig = sim._charge
    sim._charge = lambda c, l: (charges.append((c, l)), orig(c, l))   # record every charge
    print(f"\n----- {name} -----")
    done_i = 0

    def show_ok(upto):
        nonlocal done_i
        for k in range(done_i, upto):
            print(f"  call {k + 1:>2}  {task[k]:<38} OK")
        done_i = upto

    need = sim.start(task=task, p=p)
    show_ok(sim.i)
    while need:
        print(f"  call {sim.i + 1:>2}  {task[sim.i]:<38} FAILED  error code: {sim.err:<16}"
              f"(true cause, hidden from the agent: {sim.ftype})")
        a = policy(sim)
        i0, n0 = sim.i, len(charges)
        need, done = sim.act(a)
        c, l = charges[n0] if len(charges) > n0 else (0.0, 0.0)   # cost of this decision only
        print(f"           decision: {ACTION_NAMES[a].upper():<9} -> {c:.1f} cost units, {l:.1f} s")
        if sim.i > i0 or (done and sim.outcome == "success"):
            print(f"           call {i0 + 1} recovered")
            done_i = i0 + 1
            show_ok(sim.i if not done else len(task))
        if done:
            break
    print(f"  OUTCOME: {sim.outcome.upper()} | total cost {sim.cost:.1f} units | total time {sim.lat:.1f} s"
          f" | API calls {sim.calls} | reward {sim.episode_reward():.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p", type=float, default=0.3, help="API failure rate")
    ap.add_argument("--seed", type=int, default=23)
    a = ap.parse_args()
    cfg = EnvConfig()

    # find a test request whose run contains at least one failure
    seed = a.seed
    while True:
        rng = np.random.default_rng(seed)
        task = TEST[rng.integers(len(TEST))]
        probe = RecoverySim(TEST, cfg, np.random.default_rng(seed))
        if probe.start(task=task, p=a.p):
            break
        seed += 1

    print("Customer request (one test task from tau2-bench retail):")
    print("  required API calls: " + " -> ".join(task))
    print(f"  API failure rate: {a.p:.0%}   prices: retry 1 unit, backup API 3 units, human 20 units + 120 s")
    run(learned("ppo", 0), "Trained RL controller (PPO)", task, a.p, seed, cfg)
    run(RuleBased(), "Rule-based fallback (retry 2x -> backup -> human)", task, a.p, seed, cfg)


if __name__ == "__main__":
    main()