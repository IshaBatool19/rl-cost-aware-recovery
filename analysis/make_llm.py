"""Compare the LLM-only baseline (run on a Kaggle GPU) with PPO and the rules on the same episodes.

Needs results/llm_only.csv and results/llm_only_actions.csv from llm_baseline/llm_only_policy.py.
Writes results/llm_comparison.csv, table_llm_comparison.csv, stats_llm_welch.csv, table_llm_actions.csv
"""
import pandas as pd
from scipy import stats

from baselines.policies import AlwaysRetry, RuleBased
from env.recovery_env import EnvConfig
from experiments.evaluate import run_episodes, summarise
from experiments.run_all import learned, TEST

R = "results"
llm = pd.read_csv(f"{R}/llm_only.csv")
EP = 300                                  # same number of episodes and seeds as the LLM run
rows = []
for s in sorted(llm.seed.unique()):
    for p in sorted(llm.p.unique()):
        for name, pol in [("PPO (priced)", learned("ppo", s)), ("Rule-based", RuleBased()), ("Always-retry", AlwaysRetry())]:
            df, _ = run_episodes(pol, TEST, EnvConfig(), p, EP, seed=1000 + s)
            rows.append(dict(method=name, seed=s, p=p, **summarise(df)))
d = pd.concat([pd.DataFrame(rows), llm.drop(columns="unparsable")], ignore_index=True)
d.to_csv(f"{R}/llm_comparison.csv", index=False)

M = ["success_rate", "escalation_rate", "recovery_success", "mean_cost", "mean_latency", "p95_latency", "mean_reward"]
t = d.groupby(["p", "method"])[M].agg(["mean", "std"]).reset_index()
t.columns = ["_".join(c).strip("_") for c in t.columns]
t.to_csv(f"{R}/table_llm_comparison.csv", index=False)

out = []
for p in sorted(d.p.unique()):
    a = d[(d.p == p) & (d.method == "PPO (priced)")]
    b = d[(d.p == p) & (d.method == "LLM-only")]
    for m in M:
        out.append(dict(p=p, metric=m, ppo=a[m].mean(), llm=b[m].mean(), diff=a[m].mean() - b[m].mean(),
                        p_value=stats.ttest_ind(a[m], b[m], equal_var=False).pvalue))
pd.DataFrame(out).to_csv(f"{R}/stats_llm_welch.csv", index=False)

ac = pd.read_csv(f"{R}/llm_only_actions.csv")
sh = pd.crosstab([ac.p, ac.failure_type], ac.action, normalize="index").reset_index()
sh.to_csv(f"{R}/table_llm_actions.csv", index=False)
print("LLM comparison written; unparsable answers:", int(llm.unparsable.sum()))
