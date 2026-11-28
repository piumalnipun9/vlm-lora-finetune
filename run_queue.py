"""Run a queue of train/eval jobs in the background on the Colab VM.

Each job is skipped if its output already exists, so the queue can be
re-launched after a disconnect. Logs go to <runs>/<name>.log and a one-line
status per job to <runs>/queue_status.txt.

  python run_queue.py --data /content/data --runs /content/runs --results /content/results \
      --jobs zs:B zsp:B train:B:lora:8 train:B:dora:8 train:B:full
Job syntax
  zs:<design>                    zero-shot, image only
  zsp:<design>                   zero-shot with the design's text prompt
  train:<design>:<method>[:rank][:s<seed>]  train (lora/dora/full) then evaluate
                                 e.g. train:B:dora:4  train:B:full:s7  train:B:lora:8:s7
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

PROMPTS = {"A": "Describe this object.",
           "B": "Describe the object that is not dimmed.",
           "C": "Describe the object inside the red outline.",
           "D": "The second image shows an object from the first image. Describe that object."}


def sh(cmd, log):
    with open(log, "a") as f:
        f.write(f"\n$ {' '.join(cmd)}\n")
        f.flush()
        return subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--epochs", default="2")
    ap.add_argument("--jobs", nargs="+", required=True)
    a = ap.parse_args()
    runs, results = Path(a.runs), Path(a.results)
    runs.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    status = runs / "queue_status.txt"
    py = sys.executable

    for job in a.jobs:
        parts = job.split(":")
        kind, design = parts[0], parts[1]
        t0 = time.time()
        if kind in ("zs", "zsp"):
            name = f"zeroshot{'_prompt' if kind == 'zsp' else ''}_{design}"
            log = runs / f"{name}.log"
            if (results / name / "metrics.json").exists():
                continue
            cmd = [py, "evaluate.py", "--data", a.data, "--design", design, "--out", str(results / name)]
            if kind == "zsp":
                cmd += ["--prompt", PROMPTS[design]]
            rc = sh(cmd, log)
        elif kind == "train":
            method = parts[2]
            seed = next((p[1:] for p in parts[3:] if p.startswith("s")), "42")
            rank = next((p for p in parts[3:] if p.isdigit()), "8")
            name = (f"{design}_{method}" + (f"_r{rank}" if method != "full" else "")
                    + (f"_s{seed}" if seed != "42" else ""))
            log = runs / f"{name}.log"
            rc = 0
            done = (results / name / "metrics.json").exists()
            if not done and not (runs / name / "final").exists():
                cmd = [py, "train.py", "--data", a.data, "--design", design, "--method", method,
                       "--epochs", a.epochs, "--seed", seed, "--out", str(runs / name)]
                cmd += ["--grad-ckpt"] if method == "full" else ["--rank", rank]
                rc = sh(cmd, log)
            if rc == 0 and not (results / name / "metrics.json").exists():
                rc = sh([py, "evaluate.py", "--data", a.data, "--design", design,
                         "--run", str(runs / name), "--out", str(results / name)], log)
        else:
            raise SystemExit(f"bad job {job}")
        with open(status, "a") as f:
            f.write(f"{time.strftime('%H:%M:%S')} {name} {'OK' if rc == 0 else f'FAILED rc={rc}'} "
                    f"{(time.time() - t0) / 60:.1f} min\n")
    with open(status, "a") as f:
        f.write("QUEUE_DONE\n")


if __name__ == "__main__":
    main()
