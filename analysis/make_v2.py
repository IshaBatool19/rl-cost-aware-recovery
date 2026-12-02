"""Tables, statistical tests and figures for the improved controller (v2)."""
import os

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "results"
F = f"{R}/figures"
os.makedirs(F, exist_ok=True)

COL = {"PPO v1 (original)": "#2a78d6", "PPO v2 (improved)": "#eb6834", "PPO v2 without new state": "#1baf7a",
       "Rule-based": "#eda100", "Always-retry": "#e87ba4", "Contextual bandit": "#008300"}
MARK = {"PPO v1 (original)": "o", "PPO v2 (improved)": "s", "PPO v2 without new state": "^",
        "Rule-based": "D", "Always-retry": "v", "Contextual bandit": "P"}
ORDER = list(COL)
PRICES = ["default", "escalation x0.5", "escalation x2", "retry cost x3", "backup cost x3"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 2})

m = pd.read_csv(f"{R}/v2_main.csv")
m["unresolved_rate"] = 1 - m.resolved_rate
MET = ["success_rate", "escalation_rate", "deadline_miss_rate", "unresolved_rate", "mean_cost",
       "mean_latency", "p95_latency", "mean_reward"]

# ---- tables
d = m[m.prices == "default"]
t = d.groupby(["setting", "p", "method"])[MET].agg(["mean", "std"]).reset_index()
t.columns = ["_".join(c).strip("_") for c in t.columns]
t.to_csv(f"{R}/table_v2_settings.csv", index=False)

pr = m[m.p == 0.2].groupby(["setting", "prices", "method"])[MET].agg(["mean", "std"]).reset_index()
pr.columns = ["_".join(c).strip("_") for c in pr.columns]
pr.to_csv(f"{R}/table_v2_prices.csv", index=False)

# Welch t-test: v2 against every other method on the seed means
rows = []
for (setting, p, pc), g in m.groupby(["setting", "p", "prices"]):
    a = g[g.method == "PPO v2 (improved)"]
    for other in ORDER:
        if other == "PPO v2 (improved)":
            continue
        b = g[g.method == other]
        for met in ["mean_reward", "success_rate", "unresolved_rate", "deadline_miss_rate", "mean_cost", "mean_latency"]:
            x, y = a[met].values, b[met].values
            if np.allclose(x.std(), 0) and np.allclose(y.std(), 0):
                tt, pv = (0.0, 1.0) if np.isclose(x.mean(), y.mean()) else (np.inf, 0.0)
            else:
                tt, pv = stats.ttest_ind(x, y, equal_var=False)
            rows.append(dict(setting=setting, p=p, prices=pc, compared_with=other, metric=met,
                             v2_mean=x.mean(), other_mean=y.mean(), diff=x.mean() - y.mean(), t=tt, p_value=pv))
pd.DataFrame(rows).to_csv(f"{R}/stats_v2_welch.csv", index=False)

# action shares
ac = pd.read_csv(f"{R}/v2_actions.csv")
share = ac.groupby(["setting", "p", "prices", "method", "action"]).n.sum().unstack(fill_value=0)
for a_ in ["retry", "switch", "escalate", "stop"]:
    if a_ not in share:
        share[a_] = 0
share = share[["retry", "switch", "escalate", "stop"]]
share = share.div(share.sum(axis=1), axis=0).reset_index()
share.to_csv(f"{R}/table_v2_actions.csv", index=False)
ft = ac[(ac.prices == "default")].groupby(["setting", "p", "method", "failure_type", "action"]).n.sum().unstack(fill_value=0)
for a_ in ["retry", "switch", "escalate", "stop"]:
    if a_ not in ft:
        ft[a_] = 0
ft = ft[["retry", "switch", "escalate", "stop"]]
ft.div(ft.sum(axis=1), axis=0).reset_index().to_csv(f"{R}/table_v2_actions_by_failure_type.csv", index=False)

# ---- figure 6: reward in both settings and unresolved requests in the realistic setting
fig, axs = plt.subplots(1, 3, figsize=(10, 3.2))
show = ["PPO v1 (original)", "PPO v2 (improved)", "PPO v2 without new state", "Rule-based", "Always-retry"]
panels = [("original", "mean_reward", "Reward, original setting", 1),
          ("realistic", "mean_reward", "Reward, realistic setting", 1),
          ("realistic", "unresolved_rate", "Unresolved requests (%), realistic", 100)]
for ax, (setting, met, title, k) in zip(axs, panels):
    for meth in show:
        g = d[(d.setting == setting) & (d.method == meth)].groupby("p")[met].agg(["mean", "std"])
        ax.errorbar(g.index * 100, g["mean"] * k, yerr=g["std"] * k, color=COL[meth], marker=MARK[meth],
                    markersize=5, capsize=2, label=meth)
    ax.set_title(title, fontsize=9.5, color=INK)
    ax.set_xlabel("API failure rate (%)")
    ax.set_xticks([10, 20, 40])
axs[0].legend(fontsize=7, frameon=False, loc="lower left")
fig.tight_layout()
fig.savefig(f"{F}/fig6_v2_settings.png", dpi=220)
plt.close(fig)

# ---- figure 7: price adaptation (realistic setting, 20% failures)
fig, axs = plt.subplots(1, 2, figsize=(9, 3.2))
s2 = share[(share.setting == "realistic") & (share.p == 0.2)]
x = np.arange(len(PRICES))
for ax, act, title in zip(axs, ["switch", "escalate"], ["Switch to backup (% of decisions)", "Escalate to human (% of decisions)"]):
    for j, meth in enumerate(["PPO v1 (original)", "PPO v2 (improved)"]):
        v = [s2[(s2.method == meth) & (s2.prices == pc)][act].values[0] * 100 for pc in PRICES]
        ax.bar(x + (j - 0.5) * 0.38, v, width=0.36, color=COL[meth], label=meth, edgecolor="white", linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels([p_.replace(" x", "\n×").replace("default", "default\nprices") for p_ in PRICES], fontsize=7.5)
    ax.set_title(title, fontsize=9.5, color=INK)
    ax.grid(axis="x", visible=False)
axs[0].legend(fontsize=7.5, frameon=False, loc="upper left")
fig.tight_layout()
fig.savefig(f"{F}/fig7_v2_price_adaptation.png", dpi=220)
plt.close(fig)
print("v2 tables and figures written")
