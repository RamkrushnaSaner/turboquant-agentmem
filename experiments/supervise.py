"""Run a long experiment in a child process and restart it after a failure, as long as restarting helps (Stage 8b).

The child saves every answer and finished step as it goes and resumes from what is saved, so a restart repeats
nothing. A failed attempt that saved something new is restarted (after `wait_s`). One that saved nothing is restarted
once more (a passing network or GPU hiccup); a second such attempt in a row stops the run — the same error would come
back and only burn GPU time. Interrupting the notebook cell stops the child too, so no run keeps the GPU busy in the
background.
"""
from __future__ import annotations

import collections
import os
import signal
import subprocess
import sys
import time


def _stop(p: subprocess.Popen, grace_s: float = 20.0) -> None:
    if p.poll() is None:
        p.send_signal(signal.SIGTERM)
        try:
            p.wait(timeout=grace_s)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()


def run_supervised(cmd: list, progress, max_attempts: int = 4, wait_s: float = 30.0, env: dict | None = None,
                   cwd: str | None = None, out=None, idle_retries: int = 1) -> dict:
    """`progress()` → number of saved results (answers + finished steps). Returns {"ok", "checks_failed",
    "attempts", "tail"}. `idle_retries`: restarts allowed in a row after attempts that saved nothing."""
    write = out or (lambda s: (sys.stdout.write(s), sys.stdout.flush()))
    attempts, tail = [], collections.deque(maxlen=80)
    passed = checks_failed = False
    idle = 0
    for a in range(1, max_attempts + 1):
        before = progress()
        failed_here = False
        t = time.time()
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                             env=env, cwd=cwd)
        try:
            for line in p.stdout:
                write(line)
                tail.append(line)
                passed |= "ALL CHECKS PASS" in line
                failed_here |= "SOME CHECKS FAILED" in line
            checks_failed |= failed_here
            rc = p.wait()
        except KeyboardInterrupt:
            _stop(p)
            write("\nStopped by you. Everything saved so far is kept: run this cell again to continue.\n")
            raise
        after = progress()
        attempts.append({"attempt": a, "exit_code": rc, "new_results": after - before, "minutes": (time.time() - t) / 60})
        if rc == 0:
            break
        if failed_here:                                        # a failed check gives the same answer on a restart
            write(f"\n✗ Attempt {a} stopped because a check failed — not restarting: read the [FAIL] line above.\n")
            break
        idle = idle + 1 if after <= before else 0
        if idle > idle_retries:
            write(f"\n✗ Attempt {a} stopped (exit code {rc}) and, like the one before, saved nothing new — not "
                  f"restarting: the same error would come back. Read the error above.\n")
            break
        if a < max_attempts:
            what = "without saving anything new (one more try)" if idle else f"after saving {after - before} new results"
            write(f"\n⚠ Attempt {a} stopped (exit code {rc}) {what} — restarting in {wait_s:.0f} s; it continues "
                  f"from what is saved.\n")
            time.sleep(wait_s)
        else:
            write(f"\n✗ Attempt {a} stopped (exit code {rc}); no attempts left. Everything saved is kept: run the cell "
                  f"again to continue.\n")
    ok = bool(attempts) and attempts[-1]["exit_code"] == 0 and passed and not checks_failed
    return {"ok": ok, "checks_failed": checks_failed, "attempts": attempts, "tail": list(tail)}


def child_env(**extra) -> dict:
    """The current environment plus settings for a long GPU run: fewer fragmented GPU memory blocks
    (expandable segments) and no tokenizer worker threads."""
    env = dict(os.environ)
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    env.update({k: str(v) for k, v in extra.items()})
    return env
