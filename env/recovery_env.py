"""
Cost- and latency-aware API failure-recovery simulator.

Tasks come from the tau2-bench retail domain: every task is the gold sequence of API
calls a customer-support agent must make (e.g. find_user -> get_order -> return_items).
The (frozen) agent attempts each call on the primary API. When a call fails, the
recovery controller chooses one of four actions:

    0 RETRY     retry the primary API (exponential back-off latency)
    1 SWITCH    call the backup API (only READ tools have a backup)
    2 ESCALATE  hand the request to a human agent (ends the episode, partial reward)
    3 STOP      give up (ends the episode, task fails)

Every action has a monetary cost and a latency. Failures are transient, persistent or
silent, and are observed through noisy error codes.
"""
from __future__ import annotations

import json
import os
import copy
from dataclasses import dataclass, field

import numpy as np
import gymnasium as gym
from gymnasium import spaces

RETRY, SWITCH, ESCALATE, STOP = 0, 1, 2, 3
ACTION_NAMES = ["retry", "switch", "escalate", "stop"]
ERR_CODES = ["timeout", "rate_limit", "server_error", "suspected_silent"]
FAIL_TYPES = ["transient", "persistent", "silent"]

# Tools that do not call an external API, or that are themselves an escalation.
NON_API_TOOLS = {"calculate", "transfer_to_human_agents", "think"}
READ_TOOLS = {"find_user_id_by_name_zip", "find_user_id_by_email", "get_user_details",
              "get_order_details", "get_product_details", "get_item_details",
              "list_all_product_types"}


# --------------------------------------------------------------------------- tasks
def load_tasks(tau2_dir: str):
    """Return {'train': [...], 'test': [...]} where each task is a list of tool names."""
    base = os.path.join(tau2_dir, "data", "tau2", "domains", "retail")
    tasks = json.load(open(os.path.join(base, "tasks.json"), encoding="utf-8"))
    split = json.load(open(os.path.join(base, "split_tasks.json"), encoding="utf-8"))
    by_id = {}
    for t in tasks:
        acts = (t.get("evaluation_criteria") or {}).get("actions") or []
        seq = [a["name"] for a in acts if a["name"] not in NON_API_TOOLS]
        if seq:
            by_id[str(t["id"])] = seq
    out = {k: [by_id[i] for i in split[k] if i in by_id] for k in ("train", "test")}
    return out


# --------------------------------------------------------------------------- config
@dataclass
class Prices:
    primary_cost: float = 1.0      # cost units per primary call / retry
    primary_lat: float = 0.5       # seconds, multiplied by 2**k on the k-th retry
    max_backoff: float = 30.0      # back-off latency of one retry is capped (seconds)
    backup_cost: float = 3.0
    backup_lat: float = 1.5
    escalate_cost: float = 20.0
    escalate_lat: float = 120.0


@dataclass
class EnvConfig:
    fail_rates: tuple = (0.05, 0.10, 0.20)        # p is sampled from this set per episode
    type_probs: tuple = (0.5, 0.3, 0.2)           # transient, persistent, silent
    transient_repeat: float = 0.15                # P(transient failure repeats on retry)
    persistent_continue: float = 0.85             # P(outage still on at next retry)
    silent_repeat: float = 0.5                    # P(silent error repeats on primary retry)
    backup_fail_factor: float = 0.5               # backup fails with prob factor * p
    prices: Prices = field(default_factory=Prices)
    r_done: float = 1.0
    r_esc: float = 0.8
    lam_cost: float = 0.02                        # reward penalty per cost unit
    lam_lat: float = 0.002                        # reward penalty per second
    budget: float = 40.0                          # cost units, used as a state feature
    max_decisions: int = 40
    hide_error_type: bool = False                 # ablation: error codes not observed
    allow_escalate: bool = True                   # ablation: no escalation action
    # ---- v2 (improved controller); the defaults reproduce the original setting
    deadline: float | None = None                 # seconds; request abandoned if exceeded
    hard_outage_prob: float = 0.0                 # share of persistent failures that never end
    mix_realistic: float = 0.0                    # P(episode uses the realistic setting) in training
    real_deadline: float = 60.0
    real_hard_outage: float = 0.3
    randomize_prices: bool = False                # sample new prices for every episode
    price_obs: bool = False                       # prices + time left are part of the state


OBS_DIM = 14
OBS_DIM_V2 = 19


def obs_dim(cfg):
    return OBS_DIM_V2 if cfg.price_obs else OBS_DIM


def realistic(cfg=None):
    """Realistic setting: 60-second deadline per request and 30% of outages never end."""
    c = copy.deepcopy(cfg) if cfg is not None else EnvConfig()
    c.deadline, c.hard_outage_prob = c.real_deadline, c.real_hard_outage
    return c


# --------------------------------------------------------------------------- core
class RecoverySim:
    """Event-level simulator, independent of Gymnasium (used for evaluation)."""

    def __init__(self, tasks, cfg: EnvConfig, rng: np.random.Generator):
        self.tasks, self.cfg, self.rng = tasks, cfg, rng

    # ---- episode control
    def start(self, task=None, p=None):
        c = self.cfg
        self.task = task if task is not None else self.tasks[self.rng.integers(len(self.tasks))]
        self.p = p if p is not None else float(self.rng.choice(c.fail_rates))
        # v2 options: random draws happen only when an option is switched on, so the
        # original setting reproduces exactly the same random stream as before
        self.deadline, self.hard_prob = c.deadline, c.hard_outage_prob
        if c.mix_realistic > 0 and self.rng.random() < c.mix_realistic:
            self.deadline, self.hard_prob = c.real_deadline, c.real_hard_outage
        self.pr = c.prices
        if c.randomize_prices:
            u = lambda lo, hi: float(np.exp(self.rng.uniform(np.log(lo), np.log(hi))))
            self.pr = copy.copy(c.prices)
            self.pr.primary_cost *= u(1, 3)
            self.pr.backup_cost *= u(1, 3)
            k = u(0.5, 2)
            self.pr.escalate_cost *= k
            self.pr.escalate_lat *= k
        self.hard = False               # current failure is an outage that never ends
        self.i = 0                      # index of current required call
        self.cost = 0.0
        self.lat = 0.0
        self.calls = 0
        self.decisions = 0
        self.consec = 0
        self.retries = 0
        self.err = None                 # observed error code of current failure
        self.ftype = None               # true failure type of current failure
        self.outcome = None             # 'success' | 'escalated' | 'stopped' | 'timeout'
        self.log = []                   # (true_type, action) pairs
        self.had_failure = False
        self.recovered_failures = 0
        self.total_failures = 0
        return self._advance()

    def _charge(self, cost, lat):
        self.cost += cost
        self.lat += lat
        self.calls += 1

    def _is_read(self):
        return self.task[self.i] in READ_TOOLS

    def _new_failure(self):
        c = self.cfg
        self.ftype = FAIL_TYPES[self.rng.choice(3, p=c.type_probs)]
        if self.ftype == "transient":
            self.err = "timeout" if self.rng.random() < 0.6 else "rate_limit"
        elif self.ftype == "persistent":
            self.err = "server_error" if self.rng.random() < 0.7 else "timeout"
        else:
            self.err = "suspected_silent"
        self.hard = False
        if self.ftype == "persistent" and self.hard_prob > 0:
            self.hard = self.rng.random() < self.hard_prob
        self.total_failures += 1
        self.had_failure = True

    def _advance(self):
        """Make primary calls until a call fails (decision needed) or the task ends.
        Returns True if a decision is needed."""
        pr = self.pr
        while self.i < len(self.task):
            self._charge(pr.primary_cost, pr.primary_lat)
            if self.rng.random() < self.p:
                self._new_failure()
                self.consec, self.retries = 1, 0
                return True
            self.i += 1
        self.outcome = "success"
        return False

    def _call_resolved(self):
        self.recovered_failures += 1
        self.err = self.ftype = None
        self.consec = self.retries = 0
        self.i += 1
        return self._advance()

    def valid_actions(self):
        m = np.ones(4, dtype=bool)
        m[SWITCH] = self._is_read()
        m[ESCALATE] = self.cfg.allow_escalate
        return m

    def act(self, a):
        """Apply a recovery action. Returns (decision_needed, done)."""
        c, pr = self.cfg, self.pr
        if not self.valid_actions()[a]:
            a = RETRY                    # invalid choice falls back to a retry
        self.log.append((self.ftype, ACTION_NAMES[a]))
        self.decisions += 1
        if a == STOP:
            self.outcome = "stopped"
            return False, True
        if a == ESCALATE:
            self._charge(pr.escalate_cost, pr.escalate_lat)
            self.outcome = "escalated"
            return False, True
        if a == RETRY:
            self._charge(pr.primary_cost, min(pr.primary_lat * (2 ** (self.retries + 1)), pr.max_backoff))
            self.retries += 1
            if self.ftype == "transient":
                ok = self.rng.random() >= c.transient_repeat
            elif self.ftype == "persistent":
                ok = (not self.hard) and self.rng.random() >= c.persistent_continue
            else:
                ok = self.rng.random() >= c.silent_repeat
            if ok:                           # a fresh independent failure is still possible
                ok = self.rng.random() >= self.p * 0.5
        else:  # SWITCH
            self._charge(pr.backup_cost, pr.backup_lat)
            ok = self.rng.random() >= c.backup_fail_factor * self.p
        if ok:
            need = self._call_resolved()
            if self._late():
                return False, True
            return need, not need
        self.consec += 1
        if self._late():
            return False, True
        if self.decisions >= c.max_decisions:
            self.outcome = "timeout"
            return False, True
        return True, False

    def _late(self):
        """v2: the customer abandons the request when the deadline is exceeded."""
        if self.deadline is not None and self.lat > self.deadline:
            self.outcome = "deadline"
            return True
        return False

    # ---- observation
    def obs(self):
        c = self.cfg
        o = np.zeros(obs_dim(c), dtype=np.float32)
        n = len(self.task)
        o[0] = self.i / n
        o[1] = 0.0 if self._is_read() else 1.0
        if not c.hide_error_type and self.err is not None:
            o[2 + ERR_CODES.index(self.err)] = 1.0
        o[6] = min(self.consec, 10) / 10
        o[7] = min(self.retries, 10) / 10
        o[8] = min(self.calls, 40) / 40
        o[9] = min(self.cost, 2 * c.budget) / (2 * c.budget)
        o[10] = min(self.lat, 600) / 600
        o[11] = max(0.0, c.budget - self.cost) / c.budget
        o[12] = 1.0 if self._is_read() else 0.0
        o[13] = (n - self.i) / 13
        if c.price_obs:
            o[14] = min(self.pr.primary_cost / 3, 1.0)
            o[15] = min(self.pr.backup_cost / 9, 1.0)
            o[16] = min(self.pr.escalate_cost / 40, 1.0)
            o[17] = min(self.pr.escalate_lat / 240, 1.0)
            o[18] = 1.0 if self.deadline is None else max(0.0, self.deadline - self.lat) / self.deadline
        return o

    def episode_reward(self):
        c = self.cfg
        r = 0.0
        if self.outcome == "success":
            r += c.r_done
        elif self.outcome == "escalated":
            r += c.r_esc
        return r - c.lam_cost * self.cost - c.lam_lat * self.lat


# --------------------------------------------------------------------------- gym
class RecoveryEnv(gym.Env):
    """Gymnasium wrapper: one step = one recovery decision. Episodes without any
    failure need no decision and are skipped during training."""

    metadata = {"render_modes": []}

    def __init__(self, tasks, cfg: EnvConfig | None = None, seed: int | None = None):
        super().__init__()
        self.cfg = cfg or EnvConfig()
        self.observation_space = spaces.Box(0.0, 1.0, shape=(obs_dim(self.cfg),), dtype=np.float32)
        self.action_space = spaces.Discrete(4)
        self._rng = np.random.default_rng(seed)
        self.sim = RecoverySim(tasks, self.cfg, self._rng)
        self._last_r = 0.0

    def _running_reward(self):
        c = self.cfg
        return -(c.lam_cost * self.sim.cost + c.lam_lat * self.sim.lat)

    def reset(self, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
            self.sim.rng = self._rng
        while True:                       # skip episodes that need no decision
            if self.sim.start():
                break
        self._last_r = self._running_reward()
        return self.sim.obs(), {}

    def step(self, action):
        need, done = self.sim.act(int(action))
        r_now = self._running_reward()
        reward = r_now - self._last_r
        self._last_r = r_now
        if done:
            c = self.cfg
            if self.sim.outcome == "success":
                reward += c.r_done
            elif self.sim.outcome == "escalated":
                reward += c.r_esc
        truncated = self.sim.outcome == "timeout"
        terminated = done and not truncated
        obs = self.sim.obs() if not done else np.zeros(obs_dim(self.cfg), dtype=np.float32)
        return obs, float(reward), terminated, truncated, {}

    def action_masks(self):
        return self.sim.valid_actions()
