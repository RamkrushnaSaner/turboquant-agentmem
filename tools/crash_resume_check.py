"""Kill the synthetic T4 run at random moments (SIGKILL, like a Colab disconnect), cut a line in half, restart until
it finishes; then compare every answer with an uninterrupted run. Usage: python crash_resume_check.py <project>"""
import json, os, random, shutil, signal, subprocess, sys, time

proj = sys.argv[1]
env = {**os.environ, "TQ_PROFILE": "t4", "TQ_MODEL": "llama-3.2-3b"}
d = os.path.join(proj, "results", "stage8b_t4")
F = {"niah": os.path.join(d, "niah_llama-3.2-3b_synthetic.jsonl"), "lb": os.path.join(d, "longbench_llama-3.2-3b_synthetic.jsonl")}
cmd = [sys.executable, "-u", "-m", "experiments.stage8b_report", "--synthetic"]

def answers():
    out = {}
    for k, f in F.items():
        lines = open(f).read().splitlines() if os.path.exists(f) else []
        for l in lines:
            try: r = json.loads(l)
            except json.JSONDecodeError: continue
            key = (k, r["length"], r["depth"], r["config"]) if k == "niah" else (k, r["task"], r["id"], r["config"])
            out.setdefault(key, []).append(r.get("response", r.get("pred")))
    return out

shutil.rmtree(d, ignore_errors=True)
r = subprocess.run(cmd, cwd=proj, env=env, capture_output=True, text=True)
assert r.returncode == 0 and "ALL CHECKS PASS" in r.stdout, r.stdout[-2000:] + r.stderr[-2000:]
ref = answers()
print("uninterrupted:", len(ref), "answers")

shutil.rmtree(d, ignore_errors=True)
random.seed(1)
kills, cut = 0, False
for attempt in range(30):
    p = subprocess.Popen(cmd, cwd=proj, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if attempt < 6:
        time.sleep(random.uniform(4, 9))
        if p.poll() is None:
            p.send_signal(signal.SIGKILL); p.wait(); kills += 1
            if not cut and os.path.exists(F["niah"]) and os.path.getsize(F["niah"]) > 200:
                with open(F["niah"], "a") as f:
                    f.write('{"version": "x", "length": 51')       # half a line, as if cut by the disconnect
                cut = True
            print(f"  killed run {attempt + 1}; saved so far: {len(answers())}")
            continue
    out, _ = p.communicate()
    if p.returncode == 0:
        assert "ALL CHECKS PASS" in out, out[-3000:]
        break
    print(out[-2000:]); raise SystemExit("run failed")
got = answers()
dups = {k: v for k, v in got.items() if len(v) > 1}
print(f"killed {kills} times, cut a line: {cut}; answers {len(got)}; keys saved twice: {len(dups)}")
assert set(got) == set(ref), (set(ref) - set(got), set(got) - set(ref))
assert all(got[k][0] == ref[k][0] for k in ref), [k for k in ref if got[k][0] != ref[k][0]][:5]
assert not dups
st = json.load(open(os.path.join(d, "state_llama-3.2-3b_synthetic.json")))
print("sessions recorded:", len(st["sessions"]), "· steps:", sorted(st["steps"]))
print("CRASH/RESUME CHECK PASSED: every answer identical to the uninterrupted run, none computed twice")
