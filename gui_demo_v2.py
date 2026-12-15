"""Visual demo of the simulator: opens an interactive page in the web browser.

    python gui_demo.py              # failure rate 30%
    python gui_demo.py --p 0.4      # harder: 40% failures
    python gui_demo.py --seed 20    # repeat the same requests (fixed seed)
    python gui_demo.py --v2         # improved model v2 in the realistic setting
                                    # (60 s deadline, 30% of outages never end)

Real requests from the tau2-bench test tasks are run through the simulator with the
trained PPO controller and with the rule-based fallback. Every API call, failure and
decision is recorded and shown step by step in the page gui_demo.html.
"""
import argparse
import copy
import json
import os
import webbrowser

import numpy as np
import pandas as pd

from baselines.policies import RuleBased
from env.recovery_env import ACTION_NAMES, EnvConfig, RecoverySim, realistic
from experiments.run_all import TEST, learned


def record(policy, task, p, seed, cfg):
    """Run one episode and return the list of events."""
    sim = RecoverySim(TEST, cfg, np.random.default_rng(seed))
    charges = []
    orig = sim._charge
    sim._charge = lambda c, l: (charges.append((c, l)), orig(c, l))
    ev, shown = [], 0

    def oks(upto):
        nonlocal shown
        for k in range(shown, upto):
            ev.append(dict(kind="ok", call=k + 1, tool=task[k], cost=round(sim.cost, 1), time=round(sim.lat, 1)))
        shown = max(shown, upto)

    need = sim.start(task=task, p=p)
    oks(sim.i)
    while need:
        ev.append(dict(kind="fail", call=sim.i + 1, tool=task[sim.i], err=sim.err, cause=sim.ftype,
                       cost=round(sim.cost, 1), time=round(sim.lat, 1)))
        a = policy(sim)
        i0, n0 = sim.i, len(charges)
        need, done = sim.act(a)
        c, l = charges[n0] if len(charges) > n0 else (0.0, 0.0)
        fixed = sim.i > i0 or (done and sim.outcome == "success")
        ev.append(dict(kind="decision", action=ACTION_NAMES[a], dcost=c, dtime=l, fixed=fixed,
                       call=i0 + 1, cost=round(sim.cost, 1), time=round(sim.lat, 1)))
        if fixed:
            shown = i0 + 1
            oks(len(task) if done else sim.i)
        if done:
            break
    ev.append(dict(kind="end", outcome=sim.outcome, cost=round(sim.cost, 1), time=round(sim.lat, 1),
                   calls=sim.calls, reward=round(sim.episode_reward(), 3)))
    return ev


def examples(p, n, start_seed, v2=False):
    # v1: original setting. v2: realistic setting (deadline, endless outages), and the
    # v2 controller also sees the prices and the time left (price_obs).
    cfg = realistic() if v2 else EnvConfig()
    ppo, rb = learned("ppo_v2" if v2 else "ppo", 0), RuleBased()
    cfg_ppo = copy.deepcopy(cfg)
    cfg_ppo.price_obs = v2
    out, seed = [], start_seed
    while len(out) < n and seed < start_seed + 5000:
        rng = np.random.default_rng(seed)
        task = TEST[rng.integers(len(TEST))]
        probe = RecoverySim(TEST, cfg, np.random.default_rng(seed))
        if len(task) >= 3 and probe.start(task=task, p=p):
            out.append(dict(seed=seed, task=task, ppo=record(ppo, task, p, seed, cfg_ppo),
                            rule=record(rb, task, p, seed, cfg)))
        seed += 1
    # show the most instructive examples first: where the two methods end differently
    out.sort(key=lambda e: (e["ppo"][-1]["outcome"] == e["rule"][-1]["outcome"],
                            e["ppo"][-1]["outcome"] != "escalated"))
    return out


def scoreboard(p, n, start_seed, v2=False):
    """Run n random requests through both methods and count wins, losses and averages."""
    cfg = realistic() if v2 else EnvConfig()
    ppo, rb = learned("ppo_v2" if v2 else "ppo", 0), RuleBased()
    cfg_ppo = copy.deepcopy(cfg)
    cfg_ppo.price_obs = v2
    W = L = E = 0
    agg = {"ppo": [], "rule": []}
    for seed in range(start_seed + 10000, start_seed + 10000 + n):
        task = TEST[np.random.default_rng(seed).integers(len(TEST))]
        a = record(ppo, task, p, seed, cfg_ppo)[-1]
        b = record(rb, task, p, seed, cfg)[-1]
        agg["ppo"].append(a); agg["rule"].append(b)
        if abs(a["reward"] - b["reward"]) < 1e-9: E += 1
        elif a["reward"] > b["reward"]: W += 1
        else: L += 1
    def avg(lst):
        m = lambda f: float(np.mean([f(x) for x in lst]))
        return dict(success=round(100 * m(lambda x: x["outcome"] == "success"), 1),
                    human=round(100 * m(lambda x: x["outcome"] == "escalated"), 1),
                    unresolved=round(100 * m(lambda x: x["outcome"] not in ("success", "escalated")), 1),
                    cost=round(m(lambda x: x["cost"]), 2), time=round(m(lambda x: x["time"]), 1),
                    reward=round(m(lambda x: x["reward"]), 3))
    return dict(n=n, wins=W, losses=L, ties=E, ppo=avg(agg["ppo"]), rule=avg(agg["rule"]))


def summary():
    f = "results/table_main_by_p.csv"
    if not os.path.exists(f):
        return []
    t = pd.read_csv(f)
    t = t[t.p.isin([0.2, 0.4]) & t.method.isin(["PPO (priced)", "Rule-based", "Always-retry", "Contextual bandit"])]
    order = {"PPO (priced)": 0, "Rule-based": 1, "Contextual bandit": 2, "Always-retry": 3}
    t = t.assign(o=t.method.map(order)).sort_values(["p", "o"])
    return [dict(p=r.p, method=r.method, success=round(100 * r.success_rate_mean, 1),
                 escalation=round(100 * r.escalation_rate_mean, 1), cost=round(r.mean_cost_mean, 2),
                 latency=round(r.mean_latency_mean, 1), reward=round(r.mean_reward_mean, 3)) for _, r in t.iterrows()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p", type=float, default=0.3, help="API failure rate")
    ap.add_argument("--n", type=int, default=8, help="number of example requests")
    ap.add_argument("--v2", action="store_true",
                    help="show the improved model v2 in the realistic setting")
    ap.add_argument("--board", type=int, default=300,
                    help="number of random requests for the scoreboard (0 = no scoreboard)")
    ap.add_argument("--seed", type=int, default=None,
                    help="random seed; leave out to get new requests every run")
    a = ap.parse_args()
    if a.seed is None:
        a.seed = int(np.random.default_rng().integers(0, 100000))
    print("Seed used:", a.seed, "(run again with --seed", a.seed, "to repeat this demo)")
    print("Model:", "PPO v2 (improved), realistic setting" if a.v2 else "PPO v1, original setting")
    board = None
    if a.board > 0:
        print(f"Running the scoreboard on {a.board} requests (about a minute)...", flush=True)
        board = scoreboard(a.p, a.board, a.seed, a.v2)
        print("Scoreboard:", board["wins"], "won,", board["losses"], "lost,", board["ties"], "equal;",
              "average reward", board["ppo"]["reward"], "vs", board["rule"]["reward"])
    data = dict(p=a.p, v2=a.v2, examples=examples(a.p, a.n, a.seed, a.v2), summary=summary(), board=board)
    html = TEMPLATE
    out = os.path.abspath("gui_demo.html")
    with open(out, "w", encoding="utf-8") as f:
        f.write(html.replace("/*__DATA__*/null", json.dumps(data)))
    print("Opening", out)
    if os.name == "nt":
        os.startfile(out)                    # Windows: open with the default browser
    else:
        webbrowser.open("file://" + out)


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>API Failure Recovery Simulator - Demo</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  :root{
    --bg:#f7f7f5; --card:#ffffff; --ink:#1d1d1b; --ink2:#55534e; --muted:#8a877f; --line:#e3e1dc;
    --ok:#1f8a4c; --okbg:#e8f5ec; --bad:#c23b2a; --badbg:#fbeceA; --info:#2a66c9; --infobg:#e9f0fb;
    --warn:#a86400; --warnbg:#fdf2df; --human:#7a3fb0; --humanbg:#f2eafa;
  }
  *{box-sizing:border-box}
  body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 "Segoe UI",system-ui,-apple-system,sans-serif}
  header{padding:22px 32px 10px}
  h1{margin:0;font-size:24px}
  .sub{color:var(--ink2);margin-top:4px}
  main{padding:0 32px 40px;max-width:1400px}
  .how{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:14px 0 18px}
  .how div{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px}
  .how b{display:block;margin-bottom:4px}
  .how small{color:var(--ink2)}
  .bar{display:flex;flex-wrap:wrap;gap:10px;align-items:center;background:var(--card);border:1px solid var(--line);
       border-radius:10px;padding:12px 14px;margin-bottom:14px}
  select,button{font:inherit;padding:7px 12px;border-radius:8px;border:1px solid var(--line);background:#fff;cursor:pointer}
  button.primary{background:var(--ink);color:#fff;border-color:var(--ink)}
  button:disabled{opacity:.4;cursor:default}
  .step{color:var(--ink2);margin-left:auto}
  .pipe{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px;margin-bottom:14px}
  .pipe .lbl{color:var(--ink2);font-size:13px;margin-bottom:6px}
  .chips{display:flex;flex-wrap:wrap;gap:6px;align-items:center}
  .chip{font-family:Consolas,monospace;font-size:13px;padding:4px 8px;border-radius:6px;background:#f0efeb;border:1px solid var(--line)}
  .arrow{color:var(--muted)}
  .cols{display:grid;grid-template-columns:1fr 1fr;gap:14px}
  .col{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px 16px;min-height:300px}
  .col h2{margin:0 0 2px;font-size:18px}
  .col .desc{color:var(--ink2);font-size:13px;margin-bottom:10px}
  .meters{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin-bottom:10px}
  .meter{border:1px solid var(--line);border-radius:8px;padding:6px 10px}
  .meter span{display:block;color:var(--ink2);font-size:12px}
  .meter b{font-size:20px}
  .explain{background:#f4f3ef;border-radius:8px;padding:9px 12px;margin-bottom:10px;min-height:44px;color:var(--ink)}
  .ev,.end{display:flex;gap:10px;align-items:flex-start;padding:7px 10px;border-radius:8px;margin-bottom:5px;border:1px solid transparent}
  .end{display:block}
  .new{animation:pop .3s ease}
  @keyframes pop{from{opacity:0;transform:translateY(-4px)}to{opacity:1;transform:none}}
  .ev .ic{font-weight:700;width:22px;text-align:center;flex:none}
  .ev .t{flex:1}
  .ev code{font-family:Consolas,monospace;font-size:13px}
  .ev small{color:var(--ink2)}
  .ev.ok{background:var(--okbg)} .ev.ok .ic{color:var(--ok)}
  .ev.fail{background:var(--badbg);border-color:#f1c7c0} .ev.fail .ic{color:var(--bad)}
  .ev.decision{background:var(--infobg);margin-left:26px} .ev.decision .ic{color:var(--info)}
  .pill{display:inline-block;font-size:12px;font-weight:700;padding:1px 8px;border-radius:999px;color:#fff;margin-right:6px}
  .p-retry{background:#2a66c9} .p-switch{background:#a86400} .p-escalate{background:#7a3fb0} .p-stop{background:#55534e}
  .end{margin-top:10px;padding:12px 14px;border-radius:10px;font-size:15px}
  .end.success{background:var(--okbg);border:1px solid #bfe3cb}
  .end.escalated{background:var(--humanbg);border:1px solid #dcc8f0}
  .end.other{background:var(--badbg);border:1px solid #f1c7c0}
  .end b.big{font-size:18px}
  table{border-collapse:collapse;width:100%;background:var(--card);margin-top:8px}
  th,td{border:1px solid var(--line);padding:6px 10px;text-align:center;font-size:14px}
  th{background:#f0efeb}
  td:nth-child(2){text-align:left}
  .sum{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px 16px;margin-top:16px}
  .sum h3{margin:0 0 4px}
  .note{color:var(--ink2);font-size:13px}
  @media (max-width:900px){.how{grid-template-columns:1fr 1fr}.cols{grid-template-columns:1fr}}
</style>
</head>
<body>
<header>
  <h1>API Failure Recovery Simulator</h1>
  <div class="sub">Step-by-step view of one customer request: what fails, what each method decides, and what it costs.</div>
</header>
<main>
  <div class="how">
    <div><b>1. Customer request</b><small>A real task from the τ²-bench retail dataset needs a fixed sequence of API calls (shown below).</small></div>
    <div><b>2. Calls can fail</b><small>Each call fails with probability <span id="prate"></span>. The agent sees only an <i>error code</i>; the true cause (transient, persistent, silent) is hidden.</small></div>
    <div><b>3. Recovery decision</b><small><span class="pill p-retry">RETRY</span>1 unit, wait doubles<br><span class="pill p-switch">SWITCH</span>backup API, 3 units, 1.5 s<br><span class="pill p-escalate">ESCALATE</span>human, 20 units, 120 s</small></div>
    <div><b>4. Reward</b><small>+1 if completed (+0.8 if a human finishes it)<br>− 0.02 × cost − 0.002 × seconds.<br>Higher reward = done cheaply and quickly.</small></div>
  </div>

  <div class="bar">
    <label>Example request:</label>
    <select id="ex"></select>
    <button id="reset">⟲ Reset</button>
    <button id="prev">◀ Back</button>
    <button id="next" class="primary">Next step ▶</button>
    <button id="play">▶ Play</button>
    <span class="step" id="stepinfo"></span>
  </div>

  <div class="pipe">
    <div class="lbl">Required API calls for this request</div>
    <div class="chips" id="chips"></div>
  </div>

  <div class="cols">
    <div class="col" id="c-ppo">
      <h2>Trained RL controller (PPO)</h2>
      <div class="desc">Learned from 150,000 simulated decisions which action is worth its price.</div>
      <div class="meters"><div class="meter"><span>Cost (units)</span><b class="m-cost">0</b></div>
        <div class="meter"><span>Time (s)</span><b class="m-time">0</b></div>
        <div class="meter"><span>Decisions</span><b class="m-dec">0</b></div></div>
      <div class="explain"></div>
      <div class="events"></div>
    </div>
    <div class="col" id="c-rule">
      <h2>Rule-based fallback</h2>
      <div class="desc">Fixed rule: retry twice → switch to backup → hand to a human.</div>
      <div class="meters"><div class="meter"><span>Cost (units)</span><b class="m-cost">0</b></div>
        <div class="meter"><span>Time (s)</span><b class="m-time">0</b></div>
        <div class="meter"><span>Decisions</span><b class="m-dec">0</b></div></div>
      <div class="explain"></div>
      <div class="events"></div>
    </div>
  </div>

  <div class="sum" id="board"></div>

  <div class="sum">
    <h3>Overall results (not just one request)</h3>
    <div class="note">Average over the 40 test tasks, 1,000 requests per run and 5 training seeds (models trained on Kaggle).</div>
    <table id="sumt"></table>
  </div>
</main>

<script>
const DATA = /*__DATA__*/null;
const ACT = {retry:"RETRY", switch:"SWITCH", escalate:"ESCALATE", stop:"STOP"};
const SAY = {
  retry: "tried the same API again",
  switch: "switched to the backup API",
  escalate: "handed the request to a human agent",
  stop: "gave up on the request"
};
let ex = 0, k = 0, timer = null;

document.getElementById("prate").textContent = Math.round(DATA.p * 100) + "%";
if (DATA.v2) {
  document.querySelector("#c-ppo h2").textContent = "Improved RL controller (PPO v2)";
  document.querySelector("#c-ppo .desc").textContent = "Sees prices and time left; trained with random prices, deadlines and endless outages.";
  document.querySelector(".sub").textContent = "Realistic setting: each request has a 60-second deadline and 30% of outages never end.";
}
const sel = document.getElementById("ex");
DATA.examples.forEach((e, i) => {
  const a = e.ppo[e.ppo.length - 1].outcome, b = e.rule[e.rule.length - 1].outcome;
  const o = document.createElement("option");
  o.value = i;
  o.textContent = `Request ${i + 1} (${e.task.length} calls)` + (a !== b ? " - methods differ" : "");
  sel.appendChild(o);
});

function maxSteps() { const e = DATA.examples[ex]; return Math.max(e.ppo.length, e.rule.length); }

function evHTML(v) {
  if (v.kind === "ok")
    return `<div class="ev ok"><span class="ic">✓</span><span class="t">call ${v.call} <code>${v.tool}</code> OK</span></div>`;
  if (v.kind === "fail")
    return `<div class="ev fail"><span class="ic">✗</span><span class="t">call ${v.call} <code>${v.tool}</code> FAILED
      <br><small>error code seen by the agent: <b>${v.err}</b> · true cause (hidden): ${v.cause}</small></span></div>`;
  if (v.kind === "decision")
    return `<div class="ev decision"><span class="ic">→</span><span class="t"><span class="pill p-${v.action}">${ACT[v.action]}</span>
      ${v.dcost.toFixed(1)} units, ${v.dtime.toFixed(1)} s ${v.fixed ? "· <b>recovered ✓</b>" : (v.action === "escalate" ? "" : "· still failing")}</span></div>`;
  const cls = v.outcome === "success" ? "success" : (v.outcome === "escalated" ? "escalated" : "other");
  const txt = v.outcome === "success" ? "COMPLETED automatically" : (v.outcome === "escalated" ? "HANDED TO A HUMAN"
    : (v.outcome === "deadline" ? "UNRESOLVED: 60 s deadline passed, customer left" : "UNRESOLVED: " + v.outcome.toUpperCase()));
  return `<div class="end ${cls}"><b class="big">${txt}</b><br>total cost <b>${v.cost}</b> units · total time <b>${v.time}</b> s ·
    ${v.calls} API calls · reward <b>${v.reward.toFixed(3)}</b></div>`;
}

function explain(evs, name) {
  if (!evs.length) return "Press <b>Next step</b> to start the request.";
  const v = evs[evs.length - 1];
  if (v.kind === "ok") return `Call ${v.call} (<code>${v.tool}</code>) worked first time. Each normal call costs 1 unit and 0.5 s.`;
  if (v.kind === "fail") return `Call ${v.call} failed with error code <b>${v.err}</b>. ${name} must now decide what to do. (It cannot see that the real cause is <i>${v.cause}</i>.)`;
  if (v.kind === "decision") {
    let s = `${name} ${SAY[v.action]} (cost ${v.dcost.toFixed(1)} units, ${v.dtime.toFixed(1)} s).`;
    if (v.fixed) s += " The call succeeded.";
    else if (v.action === "escalate") s += " A human will finish the request: reliable, but expensive and slow.";
    else s += " It failed again.";
    return s;
  }
  return v.outcome === "success"
    ? `Done. The request was completed automatically. Reward = 1 − 0.02×${v.cost} − 0.002×${v.time} = <b>${v.reward.toFixed(3)}</b>.`
    : v.outcome === "escalated"
      ? `Done. A human finished the request. Reward = 0.8 − 0.02×${v.cost} − 0.002×${v.time} = <b>${v.reward.toFixed(3)}</b>.`
      : `The request was not completed. Reward = <b>${v.reward.toFixed(3)}</b>.`;
}

function renderCol(id, evs, name) {
  const col = document.getElementById(id), shown = evs.slice(0, k);
  const last = shown.length ? shown[shown.length - 1] : {cost: 0, time: 0};
  col.querySelector(".m-cost").textContent = last.cost ?? 0;
  col.querySelector(".m-time").textContent = last.time ?? 0;
  col.querySelector(".m-dec").textContent = shown.filter(v => v.kind === "decision").length;
  col.querySelector(".explain").innerHTML = explain(shown, name);
  col.querySelector(".events").innerHTML = shown.map((v, i) => i === shown.length - 1 ? evHTML(v).replace('class="', 'class="new ') : evHTML(v)).join("");
}

function render() {
  const e = DATA.examples[ex];
  document.getElementById("chips").innerHTML =
    e.task.map((t, i) => `<span class="chip">${i + 1}. ${t}</span>`).join('<span class="arrow">→</span>');
  renderCol("c-ppo", e.ppo, "PPO");
  renderCol("c-rule", e.rule, "The rule");
  document.getElementById("stepinfo").textContent = `step ${k} of ${maxSteps()}`;
  document.getElementById("prev").disabled = k === 0;
  document.getElementById("next").disabled = k >= maxSteps();
}

function stop() { clearInterval(timer); timer = null; document.getElementById("play").textContent = "▶ Play"; }
document.getElementById("next").onclick = () => { if (k < maxSteps()) { k++; render(); } };
document.getElementById("prev").onclick = () => { stop(); if (k > 0) { k--; render(); } };
document.getElementById("reset").onclick = () => { stop(); k = 0; render(); };
document.getElementById("play").onclick = () => {
  if (timer) return stop();
  if (k >= maxSteps()) k = 0;
  document.getElementById("play").textContent = "❚❚ Pause";
  timer = setInterval(() => { if (k >= maxSteps()) return stop(); k++; render(); }, 1100);
};
sel.onchange = () => { stop(); ex = +sel.value; k = 0; render(); };

const bd = document.getElementById("board");
if (DATA.board) {
  const b = DATA.board, nm = DATA.v2 ? "PPO v2" : "PPO";
  const row = (lab, r) => `<tr><td>${lab}</td><td>${r.success}</td><td>${r.human}</td><td>${r.unresolved}</td><td>${r.cost}</td><td>${r.time}</td><td><b>${r.reward}</b></td></tr>`;
  bd.innerHTML = `<h3>Scoreboard: ${b.n} random requests in this run (failure rate ${Math.round(DATA.p * 100)}%${DATA.v2 ? ", realistic setting" : ""})</h3>
    <div class="note">One request depends on random failures, so either method can win it. Over many requests the picture is clear.</div>
    <div class="meters" style="margin-top:10px">
      <div class="meter"><span>${nm} better</span><b style="color:var(--ok)">${b.wins}</b></div>
      <div class="meter"><span>Rule-based better</span><b style="color:var(--bad)">${b.losses}</b></div>
      <div class="meter"><span>Same result</span><b>${b.ties}</b></div></div>
    <table><tr><th>Method</th><th>Completed itself (%)</th><th>Sent to human (%)</th><th>Unresolved (%)</th><th>Cost (units)</th><th>Time (s)</th><th>Reward</th></tr>
    ${row(nm, b.ppo)}${row("Rule-based", b.rule)}</table>`;
} else bd.remove();
const st = document.getElementById("sumt");
if (DATA.summary.length) {
  st.innerHTML = "<tr><th>Failure rate</th><th>Method</th><th>Success (%)</th><th>Sent to human (%)</th><th>Cost (units)</th><th>Time (s)</th><th>Reward</th></tr>" +
    DATA.summary.map(r => `<tr><td>${Math.round(r.p * 100)}%</td><td>${r.method}</td><td>${r.success}</td><td>${r.escalation}</td><td>${r.cost}</td><td>${r.latency}</td><td>${r.reward}</td></tr>`).join("");
} else st.outerHTML = '<p class="note">Run the experiments to fill this table.</p>';
render();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()