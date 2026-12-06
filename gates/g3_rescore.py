#!/usr/bin/env python3
"""Re-score G3 solutions test by test with a per-test timeout, so a solution that hangs one hidden test loses that test
instead of the whole file (run_g3_qwen4.sh gives a hanging file 0/0). Prints one row per run directory and problem.
Usage: g3_rescore.py [run dirs ...]   (default: every gates/g3_qwen4/*/ with solutions/)"""
import glob, os, re, subprocess, sys
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EV = os.path.join(R, "gates", "g3_evaluation")
dirs = sys.argv[1:] or sorted(d for d in glob.glob(os.path.join(R, "gates", "g3_qwen4", "*")) if os.path.isdir(os.path.join(d, "solutions")))
for d in dirs:
    for sol in sorted(glob.glob(os.path.join(d, "solutions", "problem_*"))):
        n = re.search(r"problem_(\d)", sol).group(1)
        test = os.path.join(EV, f"test_eval_problem_{n}.py")
        names = re.findall(r"^def (test_\w+)", open(test).read(), re.M)
        failed = []
        for t in names:
            try:
                r = subprocess.run(["python3", "-m", "pytest", "-q", "-p", "no:cacheprovider", f"{test}::{t}"], cwd=sol,
                                   env={**os.environ, "PYTHONPATH": "."}, capture_output=True, timeout=60)
                ok = r.returncode == 0
            except subprocess.TimeoutExpired:
                ok = False; t += "(timeout)"
            if not ok: failed.append(t)
        print(f"{os.path.basename(d)}\tproblem_{n}\t{len(names) - len(failed)}/{len(names)}\t{' '.join(failed)}", flush=True)
