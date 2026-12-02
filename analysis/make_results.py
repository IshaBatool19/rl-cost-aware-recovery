"""Turn the evaluation CSVs into the tables, statistical tests and figures used in the paper."""
import glob
import json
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

# fixed colour per method (validated categorical palette, fixed order)
COL = {"PPO (priced)": "#2a78d6", "DQN (priced)": "#eb6834", "PPO (unpriced)": "#1baf7a",
       "Rule-based": "#eda100", "Always-retry": "#e87ba4", "Contextual bandit": "#008300",
       "Random": "#6250d6"}
MARK = {"PPO (priced)": "o", "DQN (priced)": "s", "PPO (unpriced)": "^", "Rule-based": "D",
        "Always-retry": "v", "Contextual bandit": "P", "Random": "X"}
ORDER = ["PPO (priced)", "DQN (priced)", "PPO (unpriced)", "Contextual bandit",
         "Rule-based", "Always-retry", "Random"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "lines.linewidth": 2})

METRICS = ["success_rate", "recovery_success", "escalation_rate", "mean_cost",
           "mean_latency", "p95_latency", "mean_api_calls", "mean_reward"]
out = {}

main = pd.read_csv(f"{R}/main.csv")
agg = main.groupby(["method", "p"])[METRICS].agg(["mean", "std"]).reset_index()
agg.columns = ["_".join(c).strip("_") for c in agg.columns]
agg.to_csv(f"{R}/table_main_by_p.csv", index=False)


def tab(df, p):
    t = df[df.p == p].set_index("method").loc[[m for m in ORDER if m in set(df.method)]]
    return t


for p in (0.10, 0.20, 0.40):
    tab(agg, p).round(4).to_csv(f"{R}/table_rq1_p{int(p*100)}.csv")

# ---- statistical tests: PPO (priced) vs every other method, per p (seed-level means)
rows = []
for p in sorted(main.p.unique()):
    a = main[(main.method == "PPO (priced)") & (main.p == p)]
    for m in ORDER[1:]:
        b = main[(main.method == m) & (main.p == p)]
        for met in ["success_rate", "mean_cost", "mean_latency", "mean_reward"]:
            t, pv = stats.ttest_ind(a[met], b[met], equal_var=False)
            rows.append(dict(p=p, compared_with=m, metric=met, ppo_mean=a[met].mean(),
                             other_mean=b[met].mean(), diff=a[met].mean() - b[met].mean(),
                             t=t, p_value=pv))
tests = pd.DataFrame(rows)
tests.to_csv(f"{R}/stats_welch_ppo_vs_others.csv", index=False)

# ---- Figure: success / cost / latency vs failure rate
fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.3))
show = ["PPO (priced)", "DQN (priced)", "PPO (unpriced)", "Rule-based", "Always-retry"]
for ax, (met, lab) in zip(axs, [("success_rate", "Task success rate"),
                                 ("mean_cost", "Mean API cost (units)"),
                                 ("mean_latency", "Mean latency (s)")]):
    for m in show:
        d = agg[agg.method == m].sort_values("p")
        y = d[f"{met}_mean"] * (100 if met == "success_rate" else 1)
        e = d[f"{met}_std"] * (100 if met == "success_rate" else 1)
        ax.errorbar(d.p * 100, y, yerr=e, color=COL[m], marker=MARK[m], markersize=5,
                    capsize=2, label=m)
    ax.axvspan(25, 42, color="#f1f0ec", zorder=0)
    ax.set_xlabel("API failure rate (%)")
    ax.set_title(lab + (" (%)" if met == "success_rate" else ""), fontsize=9.5, color=INK)
    ax.set_xticks([5, 10, 20, 30, 40])
axs[0].text(33.5, axs[0].get_ylim()[0] + 1, "unseen in\ntraining", ha="center", fontsize=7.5, color=INK2)
axs[0].legend(fontsize=7.5, frameon=False, loc="lower left")
fig.tight_layout()
fig.savefig(f"{F}/fig3_metrics_vs_failure_rate.png", dpi=220)
plt.close(fig)

# ---- RQ2: actions by true failure type (PPO, p = 0.20, default prices)
acts = pd.read_csv(f"{R}/actions.csv")
A = ["retry", "switch", "escalate", "stop"]
ACOL = {"retry": "#2a78d6", "switch": "#eb6834", "escalate": "#1baf7a", "stop": "#eda100"}


def shares(df):
    s = df.groupby("action")["count"].sum()
    s = s.reindex(A).fillna(0)
    return s / s.sum()


rq2_rows = []
for meth in ["PPO (priced)", "DQN (priced)", "PPO (unpriced)", "Rule-based"]:
    for p in (0.10, 0.20, 0.40):
        for ft in ["transient", "persistent", "silent"]:
            d = acts[(acts.method == meth) & (acts.p == p) & (acts.prices == "default") & (acts.failure_type == ft)]
            sh = shares(d)
            rq2_rows.append(dict(method=meth, p=p, failure_type=ft, **sh.to_dict(), n=int(d["count"].sum())))
rq2 = pd.DataFrame(rq2_rows)
rq2.to_csv(f"{R}/table_rq2_actions_by_failure_type.csv", index=False)

fig, axs = plt.subplots(1, 2, figsize=(10, 2.9), sharey=True)
for ax, meth in zip(axs, ["PPO (priced)", "PPO (unpriced)"]):
    d = rq2[(rq2.method == meth) & (rq2.p == 0.20)].set_index("failure_type").loc[["transient", "persistent", "silent"]]
    left = np.zeros(3)
    for a in A:
        v = d[a].values * 100
        ax.barh(range(3), v, left=left, color=ACOL[a], edgecolor="white", linewidth=1.5, label=a, height=0.6)
        for i, (l, w) in enumerate(zip(left, v)):
            if w >= 7:
                ax.text(l + w / 2, i, f"{w:.0f}%", ha="center", va="center", fontsize=7.5, color="white")
        left += v
    ax.set_yticks(range(3), ["Transient", "Persistent", "Silent"])
    ax.set_xlim(0, 100)
    ax.set_title(meth, fontsize=9.5, color=INK)
    ax.set_xlabel("Share of recovery decisions (%)")
    ax.grid(axis="y", visible=False)
axs[0].invert_yaxis()
axs[1].legend(ncol=4, fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(-0.05, -0.28))
fig.tight_layout()
fig.savefig(f"{F}/fig4_actions_by_failure_type.png", dpi=220, bbox_inches="tight")
plt.close(fig)

# ---- RQ2: actions by price condition (PPO, p = 0.20)
pc_rows = []
for pc in ["default", "escalation x0.5", "escalation x2", "retry cost x3", "backup cost x3"]:
    for meth in ["PPO (priced)", "Rule-based"]:
        d = acts[(acts.method == meth) & (acts.p == 0.20) & (acts.prices == pc)]
        pc_rows.append(dict(method=meth, prices=pc, **shares(d).to_dict()))
pd.DataFrame(pc_rows).to_csv(f"{R}/table_rq2_actions_by_price.csv", index=False)

# ---- RQ3: recovery success when failures occur
rq3 = agg[agg.method.isin(ORDER)][["method", "p", "recovery_success_mean", "recovery_success_std",
                                    "escalation_rate_mean", "mean_cost_mean"]]
rq3.to_csv(f"{R}/table_rq3_recovery.csv", index=False)

# ---- RQ4: generalisation
prices = pd.read_csv(f"{R}/prices.csv")
pa = prices.groupby(["method", "prices", "p"])[METRICS].mean().reset_index()
base = agg[agg.p.isin([0.20, 0.40])][["method", "p"] + [f"{m}_mean" for m in METRICS]]
base.columns = ["method", "p"] + METRICS
base["prices"] = "default"
gen = pd.concat([base, pa], ignore_index=True)
gen.to_csv(f"{R}/table_rq4_price_shift.csv", index=False)
indist = main[main.p <= 0.20].groupby("method")[METRICS].mean()
unseen = main[main.p >= 0.30].groupby("method")[METRICS].mean()
g = pd.DataFrame({"success_in_dist": indist.success_rate, "success_unseen_rates": unseen.success_rate,
                  "reward_in_dist": indist.mean_reward, "reward_unseen_rates": unseen.mean_reward})
g["success_drop_pts"] = (g.success_in_dist - g.success_unseen_rates) * 100
g.loc[[m for m in ORDER if m in g.index]].to_csv(f"{R}/table_rq4_failure_rate_shift.csv")

# ---- ablation
ab = pd.read_csv(f"{R}/ablation.csv")
aba = ab.groupby(["variant", "p"])[METRICS].agg(["mean", "std"]).reset_index()
aba.columns = ["_".join(c).strip("_") for c in aba.columns]
aba.to_csv(f"{R}/table_ablation.csv", index=False)

# ---- trade-off curve
par = pd.read_csv(f"{R}/pareto.csv")
fig, axs = plt.subplots(1, 2, figsize=(9, 3.3))
for ax, p in zip(axs, (0.20, 0.40)):
    d = par[(par.p == p) & par.lam_scale.notna()].groupby("lam_scale")[["success_rate", "mean_cost"]].mean().reset_index()
    ax.plot(d.mean_cost, d.success_rate * 100, color=COL["PPO (priced)"], marker="o", markersize=5, label="PPO, varying cost weight")
    offs = {0.0: (-4, 6), 0.25: (-6, -12), 0.5: (-4, 6), 1.0: (-22, -12), 2.0: (6, -10), 4.0: (6, -4)}
    for _, r in d.iterrows():
        ax.annotate(f"λ×{r.lam_scale:g}", (r.mean_cost, r.success_rate * 100), textcoords="offset points",
                    xytext=offs[r.lam_scale], fontsize=7.5, color=INK2)
    ax.margins(y=0.12)
    for bname in ["Rule-based", "Always-retry"]:
        b = par[(par.p == p) & (par.baseline == bname)][["success_rate", "mean_cost"]].mean()
        ax.scatter(b.mean_cost, b.success_rate * 100, color=COL[bname], marker=MARK[bname], s=45, zorder=3, label=bname)
    ax.set_xlabel("Mean API cost per request (units)")
    ax.set_ylabel("Task success rate (%)")
    ax.set_title(f"Failure rate {int(p*100)}%", fontsize=9.5, color=INK)
axs[0].legend(fontsize=7.5, frameon=False, loc="lower right")
fig.tight_layout()
fig.savefig(f"{F}/fig5_success_cost_tradeoff.png", dpi=220)
plt.close(fig)
par.groupby(["p", "lam_scale"])[["success_rate", "escalation_rate", "mean_cost", "mean_latency"]].mean().reset_index().to_csv(f"{R}/table_tradeoff.csv", index=False)

# ---- training curves
fig, ax = plt.subplots(figsize=(5.5, 3.1))
for tag, name in [("ppo", "PPO (priced)"), ("dqn", "DQN (priced)")]:
    curves = []
    for f in sorted(glob.glob(f"models/{tag}_s?_monitor.monitor.csv")):
        m = pd.read_csv(f, skiprows=1)
        steps = m.l.cumsum().values
        rew = m.r.rolling(2000, min_periods=200).mean().values
        grid = np.linspace(5_000, 150_000, 60)
        curves.append(np.interp(grid, steps, rew))
    c = np.array(curves)
    ax.plot(grid / 1000, c.mean(0), color=COL[name], label=name)
    ax.fill_between(grid / 1000, c.mean(0) - c.std(0), c.mean(0) + c.std(0), color=COL[name], alpha=0.15, linewidth=0)
ax.set_xlabel("Training steps (thousands of recovery decisions)")
ax.set_ylabel("Episode return (rolling mean)")
ax.legend(fontsize=8, frameon=False, loc="lower right")
fig.tight_layout()
fig.savefig(f"{F}/fig2_training_curves.png", dpi=220)
plt.close(fig)

# ---- training time
metas = [json.load(open(f)) for f in glob.glob("models/*_meta.json")]
pd.DataFrame(metas).to_csv(f"{R}/training_runs.csv", index=False)
print("tables and figures written")
