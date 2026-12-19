"""The synthetic A4 run under the supervisor; its child is SIGKILLed twice (once per model) in the middle of the units.
Expect: two restarts, ALL CHECKS PASS, every unit's results identical to an uninterrupted run, every unit saved once."""
import json, os, shutil, signal, subprocess, sys, threading, time
proj = sys.argv[1]; os.chdir(proj); sys.path.insert(0, proj)
import numpy as np
from experiments import stage_a4 as S
from experiments.supervise import child_env, run_supervised
d = os.path.join(proj, "results", "a4_synthetic")
cmd = [sys.executable, "-u", "-m", "experiments.stage_a4", "--synthetic"]

def units():
    out = {}
    for k in S.MODELS:
        lines = [json.loads(l) for l in open(os.path.join(d, k, "manifest.jsonl"))]
        names = [l["unit"] for l in lines]
        assert len(names) == len(set(names)), (k, "a unit saved twice")
        for u in names:
            z = np.load(os.path.join(d, k, "units", f"{u}.npz"))
            out[(k, u)] = {f: z[f] for f in z.files}
    return out

def lines(k):
    p = os.path.join(d, k, "manifest.jsonl")
    return sum(1 for _ in open(p)) if os.path.exists(p) else 0

shutil.rmtree(d, ignore_errors=True)
assert subprocess.run(cmd, capture_output=True).returncode == 0
ref = units(); shutil.rmtree(d, ignore_errors=True)
real_popen, kills = subprocess.Popen, []
def popen(*a, **k):
    p = real_popen(*a, **k)
    if len(kills) < 2:
        key = S.MODELS[len(kills)]
        def killer():
            while p.poll() is None:
                if lines(key) >= 12:
                    os.kill(p.pid, signal.SIGKILL); kills.append((key, lines(key))); return
                time.sleep(0.02)
        threading.Thread(target=killer, daemon=True).start()
    return p
subprocess.Popen = popen
log = []
res = run_supervised(cmd, lambda: S.progress_count(synthetic=True), max_attempts=4, wait_s=1, env=child_env(), out=log.append)
subprocess.Popen = real_popen
got = units()
print("attempts:", [(a["attempt"], a["exit_code"], a["new_results"]) for a in res["attempts"]], "kills:", kills)
print("".join(log)[-600:])
assert res["ok"] and len(kills) == 2 and len(res["attempts"]) == 3
assert set(got) == set(ref)
assert all(set(got[u]) == set(ref[u]) and all(np.array_equal(got[u][f], ref[u][f]) for f in ref[u]) for u in ref)
print(f"A4 SUPERVISOR LIVE CHECK PASSED: killed twice mid-run, restarted, {len(ref)} units identical, each saved once")
