"""Quick demo (about 3-5 minutes): train one PPO controller and compare it with the baselines.

    python demo.py
"""
import subprocess, sys
import pandas as pd
from env.recovery_env import EnvConfig
from baselines.policies import RandomPolicy, AlwaysRetry, RuleBased
from experiments.evaluate import run_episodes, summarise

print("Step 1: training PPO (150,000 decisions) ...", flush=True)
subprocess.run([sys.executable, "-m", "agents.train", "--algo", "ppo", "--seed", "0",
                "--steps", "150000", "--tag", "demo_ppo"], check=True)

from experiments.run_all import learned, TEST   # loads the 40 test tasks
print("\nStep 2: evaluating on the 40 test tasks (20% API failure rate, 500 episodes each) ...", flush=True)
rows = []
for name, pol in [("PPO (just trained)", learned("demo_ppo", 0)), ("Rule-based", RuleBased()),
                  ("Always-retry", AlwaysRetry()), ("Random", RandomPolicy())]:
    df, _ = run_episodes(pol, TEST, EnvConfig(), 0.20, 500, seed=1000)
    s = summarise(df)
    rows.append({"Method": name, "Success %": round(100 * s["success_rate"], 1),
                 "Escalation %": round(100 * s["escalation_rate"], 1), "Cost": round(s["mean_cost"], 2),
                 "Latency (s)": round(s["mean_latency"], 1), "Reward": round(s["mean_reward"], 3)})
print("\n" + pd.DataFrame(rows).to_string(index=False))
