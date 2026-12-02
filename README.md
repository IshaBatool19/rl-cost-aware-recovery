# Cost- and Latency-Aware RL for API Failure Recovery (Isha Batool, 025539/MSCS/F26)

Code, trained models and results for the research paper.

## Folder layout
- `data/tau2-bench/` – retail tasks from τ²-bench (MIT licence, Sierra Research): `tasks.json`, `split_tasks.json`
- `env/recovery_env.py` – simulator (Gymnasium environment) with transient, persistent and silent API failures
- `baselines/policies.py` – Random, Always-retry, Rule-based, Contextual bandit
- `agents/train.py` – training (DQN, Maskable PPO, bandit)
- `experiments/jobs.txt` – the 42 training runs of the original controller (v1)
- `experiments/jobs_v2.txt` – the 10 training runs of the improved controller (v2) and its ablation
- `experiments/run_v2.py`, `analysis/make_v2.py` – evaluation, tables and figures of v2
- `experiments/run_all.py` – evaluation on the 40 test tasks
- `analysis/make_results.py` – tables (CSV) and figures (PNG) in `results/`
- `llm_baseline/llm_only_policy.py` – LLM-only baseline (run on a Kaggle T4 GPU; results in `results/llm_only*.csv`)
- `analysis/make_llm.py` – compares the LLM-only baseline with PPO and the rules on the same seeds
- `models/` – the trained models used in the paper
- `tests/` – unit tests for the simulator

## Setup (Windows PowerShell)
```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q tests
```

## Quick demo (3-5 minutes): train one PPO model and compare with baselines
```
python demo.py
```

## Full study from scratch (train all 52 models + evaluate + tables/figures, about 2-3 hours)
```
python run_everything.py
```

## Only evaluate the models already included (about 15 minutes)
```
python run_everything.py --skip-train
```
Results are written to `results/` (CSV tables) and `results/figures/` (PNG figures).

## Run everything on Kaggle (free GPU) — recommended
1. kaggle.com → Datasets → New Dataset → upload `rl-cost-aware-recovery.zip`.
2. kaggle.com → Code → New Notebook → File → Import Notebook → `kaggle_run.ipynb`.
3. Right panel: Add Input → your dataset; Accelerator = GPU; Internet = On.
4. Save Version → Save & Run All (Commit). After it finishes, download `kaggle_results.zip` from the Output tab.

## LLM-only baseline (Google Colab, free T4 GPU)
Upload this folder to Colab, then:
```
pip install -r requirements.txt transformers accelerate
python -m llm_baseline.llm_only_policy --episodes 300
```
