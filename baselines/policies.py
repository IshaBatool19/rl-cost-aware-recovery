"""Non-learning baseline recovery policies. Each policy maps the simulator state to an action."""
import numpy as np
from env.recovery_env import RETRY, SWITCH, ESCALATE, STOP


class RandomPolicy:
    name = "Random"

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def __call__(self, sim):
        valid = np.flatnonzero(sim.valid_actions())
        return int(self.rng.choice(valid))


class AlwaysRetry:
    """Retry with exponential back-off up to `limit` times per call, then stop."""
    name = "Always-retry"

    def __init__(self, limit=5):
        self.limit = limit

    def __call__(self, sim):
        return RETRY if sim.retries < self.limit else STOP


class RuleBased:
    """Common hand-coded fallback: retry twice, then switch to the backup (if any),
    then escalate to a human."""
    name = "Rule-based"

    def __call__(self, sim):
        if sim.retries < 2:
            return RETRY
        valid = sim.valid_actions()
        if valid[SWITCH] and sim.consec <= 3:
            return SWITCH
        return ESCALATE if valid[ESCALATE] else STOP


class SB3Policy:
    """Wraps a trained Stable-Baselines3 model (DQN or MaskablePPO)."""

    def __init__(self, model, name, masked=False):
        self.model, self.name, self.masked = model, name, masked

    def __call__(self, sim):
        obs = sim.obs()
        if self.masked:
            a, _ = self.model.predict(obs, deterministic=True, action_masks=sim.valid_actions())
        else:
            a, _ = self.model.predict(obs, deterministic=True)
        return int(a)


class BanditPolicy:
    """Tabular contextual bandit: context = (error code, retries bucket, backup available).
    Learns the immediate value of each action (reward until the current failed call is
    resolved or the episode ends), i.e. a one-step decision without planning ahead."""
    name = "Contextual bandit"

    def __init__(self, eps=0.1, seed=0):
        self.q, self.n = {}, {}
        self.eps = eps
        self.rng = np.random.default_rng(seed)
        self.greedy = False

    @staticmethod
    def context(sim):
        return (sim.err, min(sim.retries, 3), bool(sim.valid_actions()[SWITCH]))

    def __call__(self, sim):
        ctx = self.context(sim)
        valid = np.flatnonzero(sim.valid_actions())
        if (not self.greedy) and self.rng.random() < self.eps:
            return int(self.rng.choice(valid))
        qs = self.q.get(ctx, np.zeros(4))
        return int(valid[np.argmax(qs[valid])])

    def update(self, ctx, a, r):
        q = self.q.setdefault(ctx, np.zeros(4))
        n = self.n.setdefault(ctx, np.zeros(4))
        n[a] += 1
        q[a] += (r - q[a]) / n[a]
