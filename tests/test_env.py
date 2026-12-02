import numpy as np
from env.recovery_env import load_tasks, RecoverySim, RecoveryEnv, EnvConfig, RETRY, SWITCH, ESCALATE, STOP
from baselines.policies import AlwaysRetry, RuleBased, RandomPolicy
from experiments.evaluate import run_episodes, summarise

TASKS = load_tasks("data/tau2-bench")

def test_split_sizes():
    assert len(TASKS["train"]) > 60 and len(TASKS["test"]) > 30

def test_no_failures_always_succeeds():
    df, _ = run_episodes(AlwaysRetry(), TASKS["test"], EnvConfig(), p=0.0, n_episodes=200, seed=1)
    assert df.success.mean() == 1.0
    assert (df.api_calls == df.n_calls_required).all()
    assert np.allclose(df.cost, df.n_calls_required * 1.0)

def test_cost_accounting():
    cfg = EnvConfig()
    sim = RecoverySim(TASKS["test"], cfg, np.random.default_rng(0))
    for _ in range(200):
        need = sim.start(p=0.4)
        while need:
            need, done = sim.act(ESCALATE)
            if done: break
        if sim.outcome == "escalated":
            assert sim.cost >= cfg.prices.escalate_cost
            return
    raise AssertionError("no escalation happened")

def test_episodes_terminate():
    df, _ = run_episodes(RandomPolicy(0), TASKS["test"], EnvConfig(), p=0.4, n_episodes=500, seed=2)
    assert set(df.outcome) <= {"success", "escalated", "stopped", "timeout"}

def test_reproducible():
    a, _ = run_episodes(RuleBased(), TASKS["test"], EnvConfig(), p=0.2, n_episodes=300, seed=5)
    b, _ = run_episodes(RuleBased(), TASKS["test"], EnvConfig(), p=0.2, n_episodes=300, seed=5)
    assert a.equals(b)

def test_gym_env_runs():
    env = RecoveryEnv(TASKS["train"], seed=0)
    obs, _ = env.reset(seed=0)
    for _ in range(1000):
        m = env.action_masks()
        a = int(np.random.choice(np.flatnonzero(m)))
        obs, r, term, trunc, _ = env.step(a)
        assert obs.shape == (14,)
        if term or trunc:
            obs, _ = env.reset()

def test_backoff_capped():
    cfg = EnvConfig()
    sim = RecoverySim(TASKS["test"], cfg, np.random.default_rng(3))
    for _ in range(500):
        need = sim.start(p=0.4)
        if need and sim.task[sim.i]:
            lat0 = sim.lat
            for _ in range(12):
                need, done = sim.act(0)
                if not need or done: break
            assert sim.lat - lat0 <= 12 * (cfg.prices.max_backoff + cfg.prices.primary_lat) + 1e-6


def test_v2_options():
    from env.recovery_env import realistic, obs_dim, OBS_DIM_V2, RETRY, ESCALATE
    c = realistic()
    c.price_obs = True
    c.randomize_prices = True
    assert obs_dim(c) == OBS_DIM_V2
    sim = RecoverySim(TASKS["train"], c, np.random.default_rng(1))
    outcomes = set()
    for _ in range(300):
        need = sim.start(p=0.4)
        if need:
            assert sim.obs().shape == (OBS_DIM_V2,)
        assert 1.0 <= sim.pr.primary_cost <= 3.0 and 10.0 <= sim.pr.escalate_cost <= 40.0
        while need:
            need, done = sim.act(RETRY)
            if done:
                break
        outcomes.add(sim.outcome)
    assert "deadline" in outcomes          # endless outages + deadline end some requests
    sim.start(p=1.0)
    sim.act(ESCALATE)
    assert sim.outcome == "escalated"      # escalation is not cut by the deadline
