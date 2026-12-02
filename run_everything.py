"""Run the whole study from scratch: train all models (v1: 42 runs, v2: 10 runs), evaluate,
make tables and figures.

    python run_everything.py              # train + evaluate + results (about 2-3 hours on a laptop CPU)
    python run_everything.py --skip-train # only evaluate the models already in models/ (about 15 min)
    python run_everything.py --workers 4  # train 4 models at the same time (Kaggle has 4 CPU cores)
"""
import subprocess, sys, time, argparse, os
from concurrent.futures import ThreadPoolExecutor

ap = argparse.ArgumentParser()
ap.add_argument("--skip-train", action="store_true")
ap.add_argument("--workers", type=int, default=1)
args = ap.parse_args()
PY = sys.executable
t0 = time.time()

if not args.skip_train:
    jobs = [l.split() for f in ("experiments/jobs_v2.txt", "experiments/jobs.txt")
            for l in open(f) if l.strip()]          # the longer v2 runs first
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")          # small networks train faster on the CPU
    if args.workers > 1:
        env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    done = [0]

    def train(job):
        subprocess.run([PY, "-m", "agents.train", *job], check=True, env=env,
                       stdout=subprocess.DEVNULL if args.workers > 1 else None)
        done[0] += 1
        print(f"[{done[0]}/{len(jobs)}] trained: {' '.join(job)}   ({(time.time()-t0)/60:.0f} min so far)", flush=True)

    with ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(train, jobs))

print("\nEvaluating all methods on the 40 test tasks ...", flush=True)
subprocess.run([PY, "-m", "experiments.run_all"], check=True)
print("\nEvaluating the improved controller (v2) ...", flush=True)
subprocess.run([PY, "-m", "experiments.run_v2"], check=True)
print("\nMaking tables and figures ...", flush=True)
subprocess.run([PY, "-m", "analysis.make_results"], check=True)
subprocess.run([PY, "-m", "analysis.make_v2"], check=True)
print(f"\nDone in {(time.time()-t0)/60:.0f} min. Results: results/*.csv   Figures: results/figures/*.png")
