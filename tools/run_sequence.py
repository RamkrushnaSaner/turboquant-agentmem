"""Execute the stage notebooks in order in a fresh, empty project folder (local, no Drive).
Frozen notebooks (already delivered) are run as-is except for the Drive cell, which is switched
to a local folder. Usage: python run_sequence.py <project_dir> <work_dir> <nb1> <nb2> ...
"""
import os
import shutil
import sys
import time

import nbformat
from nbclient import NotebookClient

proj, work, nbs = sys.argv[1], sys.argv[2], sys.argv[3:]
if os.environ.get('KEEP_WORK') != '1':
    shutil.rmtree(work, ignore_errors=True)
os.makedirs(work, exist_ok=True)
os.environ["TQ_PROJECT_DIR"] = work
for path in nbs:
    nb = nbformat.read(path, as_version=4)
    for c in nb.cells:
        if c.cell_type == "code" and "USE_DRIVE = True" in c.source:
            c.source = c.source.replace("USE_DRIVE = True", "USE_DRIVE = False").replace(
                "'/content/turboquant_project'", "os.environ.get('TQ_PROJECT_DIR', '/tmp/tq_nb_test')")
        if c.cell_type == "code" and c.source.startswith("!pip"):
            c.source = "pass  # pip install skipped locally"
    t = time.time()
    client = NotebookClient(nb, timeout=3600, kernel_name="python3", resources={"metadata": {"path": "/tmp"}})
    client.execute()
    out_path = os.path.join("/tmp", "executed_" + os.path.basename(path))
    nbformat.write(nb, out_path)
    tail = []
    for c in nb.cells:
        for o in c.get("outputs", []):
            if o.get("output_type") == "stream":
                tail.append(o["text"])
    text = "".join(tail)
    gate = [l for l in text.splitlines() if "GATE PASSED" in l or "ALL CHECKS PASS" in l or l.startswith("Tests:")]
    print(f"{os.path.basename(path)}: OK in {time.time() - t:.0f} s :: {gate}", flush=True)
