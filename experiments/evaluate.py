"""Run a recovery policy on full episodes and record per-episode metrics."""
import numpy as np
import pandas as pd
from env.recovery_env import RecoverySim, EnvConfig, ACTION_NAMES


def run_episodes(policy, tasks, cfg: EnvConfig, p, n_episodes, seed):
    """Evaluate `policy` on `n_episodes` episodes at failure rate `p`.
    Episodes are drawn from `tasks` in a fixed order given `seed`, so every method sees
    the same tasks and the same random stream for task selection."""
    task_rng = np.random.default_rng(seed)
    sim_rng = np.random.default_rng(seed + 10_000)
    sim = RecoverySim(tasks, cfg, sim_rng)
    rows, action_log = [], []
    for ep in range(n_episodes):
        task = tasks[task_rng.integers(len(tasks))]
        need = sim.start(task=task, p=p)
        while need:
            a = policy(sim)
            need, done = sim.act(a)
            if done:
                break
        rows.append(dict(
            episode=ep, p=p, n_calls_required=len(task), outcome=sim.outcome,
            success=int(sim.outcome == "success"),
            escalated=int(sim.outcome == "escalated"),
            resolved=int(sim.outcome in ("success", "escalated")),
            had_failure=int(sim.had_failure), failures=sim.total_failures,
            cost=sim.cost, latency=sim.lat, api_calls=sim.calls,
            decisions=sim.decisions, reward=sim.episode_reward(),
        ))
        action_log.extend(sim.log)
    df = pd.DataFrame(rows)
    acts = pd.DataFrame(action_log, columns=["failure_type", "action"])
    return df, acts


def summarise(df):
    f = df[df.had_failure == 1]
    return dict(
        success_rate=df.success.mean(),
        resolved_rate=df.resolved.mean(),
        escalation_rate=df.escalated.mean(),
        deadline_miss_rate=(df.outcome == "deadline").mean(),
        recovery_success=f.success.mean() if len(f) else np.nan,
        mean_cost=df.cost.mean(),
        mean_latency=df.latency.mean(),
        p95_latency=df.latency.quantile(0.95),
        mean_api_calls=df.api_calls.mean(),
        mean_reward=df.reward.mean(),
    )
