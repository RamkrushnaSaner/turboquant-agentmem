"""The real synthetic T4 run under the supervisor; its child is SIGKILLed twice mid-run (as a crash). Expect: two
restarts, final ALL CHECKS PASS, answers identical to an uninterrupted run, nothing computed twice."""
import json, os, shutil, signal, subprocess, sys, threading, time
proj = sys.argv[1]; os.chdir(proj); sys.path.insert(0, proj)
os.environ.update(TQ_PROFILE="t4", TQ_MODEL="llama-3.2-3b")
from experiments import stage8b_report as S8
from experiments.supervise import child_env, run_supervised
d = os.path.join(proj, "results", "stage8b_t4")
cmd = [sys.executable, "-u", "-m", "experiments.stage8b_report", "--synthetic"]
def answers():
    out = {}
    for f in os.listdir(d):
        if f.endswith(".jsonl"):
            for l in open(os.path.join(d, f)):
                try: r = json.loads(l)
                except json.JSONDecodeError: continue
                k = (f, r.get("length"), r.get("depth"), r.get("task"), r.get("id"), r["config"])
                out.setdefault(k, []).append(r.get("response", r.get("pred")))
    return out
shutil.rmtree(d, ignore_errors=True)
assert subprocess.run(cmd, capture_output=True).returncode == 0
ref = answers(); shutil.rmtree(d, ignore_errors=True)
real_popen, kills = subprocess.Popen, []
def popen(*a, **k):
    p = real_popen(*a, **k)
    if len(kills) < 2:
        def killer():
            time.sleep(7 + 5 * len(kills))
            if p.poll() is None:
                os.kill(p.pid, signal.SIGKILL); kills.append(p.pid)
        threading.Thread(target=killer, daemon=True).start()
    return p
subprocess.Popen = popen
log = []
res = run_supervised(cmd, lambda: S8.progress_count(synthetic=True), max_attempts=4, wait_s=1, env=child_env(), out=log.append)
subprocess.Popen = real_popen
got = answers()
print("attempts:", [(a["attempt"], a["exit_code"], a["new_results"]) for a in res["attempts"]], "kills:", len(kills))
print("ok", res["ok"], "checks_failed", res["checks_failed"]); print("".join(log)[-3000:]); assert res["ok"] and len(kills) == 2 and len(res["attempts"]) == 3
assert set(got) == set(ref) and all(len(v) == 1 and v == ref[k] for k, v in got.items())
print("SUPERVISOR LIVE CHECK PASSED: restarted twice, answers identical to the uninterrupted run, none twice")
