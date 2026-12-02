"""LLM-only recovery baseline (needs a GPU: Kaggle or Google Colab).

A frozen, open-source instruction-tuned LLM is shown the failed call and chooses the
recovery action itself.

    python -m llm_baseline.llm_only_policy --model Qwen/Qwen2.5-1.5B-Instruct --episodes 300

Writes results/llm_only.csv (metrics per seed and failure rate) and
results/llm_only_actions.csv (actions by true failure type).
"""
import argparse
import os
import re

import pandas as pd

from env.recovery_env import load_tasks, EnvConfig, ACTION_NAMES, RETRY, STOP
from experiments.evaluate import run_episodes, summarise

PROMPT = """You are the error-recovery module of a customer-support AI agent.
The agent is completing a customer request by calling APIs. An API call just failed.

Current API: {tool} ({kind} operation)
Error code: {err}
Retries already made on this call: {retries}
Calls made so far: {calls} | money spent: {cost:.1f} units | time spent: {lat:.1f} s
Backup API available: {backup}

Prices: retry = {pc} unit (waiting time doubles with each retry), switch to backup = {bc} units,
escalate to a human agent = {ec} units and about {el:.0f} s (always resolves the request),
stop = 0 units (the request fails).

Choose exactly one action from: {options}.
Answer with the action word only."""


class LLMOnlyPolicy:
    name = "LLM-only"

    def __init__(self, model_name):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.float16, device_map="auto")
        self.invalid = 0

    def __call__(self, sim):
        pr = sim.pr
        valid = [ACTION_NAMES[i] for i, v in enumerate(sim.valid_actions()) if v]
        msg = PROMPT.format(
            tool=sim.task[sim.i], kind="read" if sim._is_read() else "write",
            err=sim.err, retries=sim.retries, calls=sim.calls, cost=sim.cost, lat=sim.lat,
            backup="yes" if sim.valid_actions()[1] else "no", pc=pr.primary_cost,
            bc=pr.backup_cost, ec=pr.escalate_cost, el=pr.escalate_lat,
            options=", ".join(valid))
        text = self.ask(msg).lower()
        for i, a in enumerate(ACTION_NAMES):
            if re.search(rf"\b{a}\b", text) and a in valid:
                return i
        self.invalid += 1
        return RETRY if sim.retries < 5 else STOP   # fallback for unparsable answers

    def ask(self, msg):
        chat = self.tok.apply_chat_template([{"role": "user", "content": msg}],
                                            tokenize=False, add_generation_prompt=True)
        ids = self.tok(chat, return_tensors="pt").to(self.model.device)
        out = self.model.generate(**ids, max_new_tokens=5, do_sample=False)
        return self.tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True).lower()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--episodes", type=int, default=300)
    a = ap.parse_args()
    tasks = load_tasks(os.environ.get("TAU2_DIR", "data/tau2-bench"))["test"]
    pol = LLMOnlyPolicy(a.model)
    run(pol, tasks, a.episodes)


def run(pol, tasks, episodes):
    rows, acts = [], []
    os.makedirs("results", exist_ok=True)
    for s in range(3):
        for p in (0.10, 0.20, 0.40):
            before = pol.invalid
            df, ac = run_episodes(pol, tasks, EnvConfig(), p, episodes, seed=1000 + s)
            rows.append(dict(method="LLM-only", seed=s, p=p, **summarise(df), unparsable=pol.invalid - before))
            ac["seed"], ac["p"] = s, p
            acts.append(ac)
            print(rows[-1], flush=True)
            pd.DataFrame(rows).to_csv("results/llm_only.csv", index=False)   # saved after every step
    pd.concat(acts).to_csv("results/llm_only_actions.csv", index=False)
    print("done; unparsable answers:", pol.invalid)


if __name__ == "__main__":
    main()
