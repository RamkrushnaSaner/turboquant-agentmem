"""The synthetic A3 run under the supervisor; its child is SIGKILLed twice in the middle of embedding (once per
model, as a crash). Expect: two restarts, ALL CHECKS PASS, vectors identical to an uninterrupted run, every shard
written exactly once."""
import json, os, shutil, signal, subprocess, sys, threading, time
proj = sys.argv[1]; os.chdir(proj); sys.path.insert(0, proj)
import numpy as np
from experiments import stage_a3 as S, agentmem_embed as E
from experiments.supervise import child_env, run_supervised
d = os.path.join(proj, "results", "a3_synthetic")
cmd = [sys.executable, "-u", "-m", "experiments.stage_a3", "--synthetic"]

def vectors():
    out = {}
    for k in E.ORDER:
        for part in ("queries", "memory"):
            sd = os.path.join(d, "emb", k, part)
            st = json.load(open(os.path.join(sd, "state.json")))
            lines = [json.loads(l) for l in open(os.path.join(sd, "manifest.jsonl"))]
            assert len(lines) == len({l["shard"] for l in lines}) == -(-st["n"] // st["shard"]), (k, part, len(lines))
            out[(k, part)] = np.concatenate([np.load(os.path.join(sd, "shards", f"s{i:05d}.npy")) for i in range(len(lines))])
    return out

def lines(k):
    p = os.path.join(d, "emb", k, "memory", "manifest.jsonl")
    return sum(1 for _ in open(p)) if os.path.exists(p) else 0

shutil.rmtree(d, ignore_errors=True)
assert subprocess.run(cmd, capture_output=True).returncode == 0
ref = vectors(); shutil.rmtree(d, ignore_errors=True)
real_popen, kills = subprocess.Popen, []
def popen(*a, **k):
    p = real_popen(*a, **k)
    if len(kills) < 2:
        key = E.ORDER[len(kills)]
        def killer():
            while p.poll() is None:
                if lines(key) >= 6:
                    os.kill(p.pid, signal.SIGKILL); kills.append((p.pid, key, lines(key))); return
                time.sleep(0.02)
        threading.Thread(target=killer, daemon=True).start()
    return p
subprocess.Popen = popen
log = []
res = run_supervised(cmd, lambda: S.progress_count(synthetic=True), max_attempts=4, wait_s=1, env=child_env(), out=log.append)
subprocess.Popen = real_popen
got = vectors()
print("attempts:", [(a["attempt"], a["exit_code"], a["new_results"]) for a in res["attempts"]], "kills:", kills)
print("".join(log)[-1500:])
assert res["ok"] and len(kills) == 2 and len(res["attempts"]) == 3
assert set(got) == set(ref) and all(np.array_equal(got[k], ref[k]) for k in ref)
print("A3 SUPERVISOR LIVE CHECK PASSED: killed twice mid-embedding, restarted, vectors identical, every shard once")
