"""Shared cell builders for the stage notebooks."""
import os

import nbformat as nbf


class NotebookBuilder:
    def __init__(self, proj: str, local: bool):
        self.proj, self.local, self.cells = proj, local, []

    def md(self, s):
        self.cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))

    def code(self, s):
        self.cells.append(nbf.v4.new_code_cell(s.strip("\n")))

    def writefile(self, rel):
        with open(os.path.join(self.proj, rel)) as f:
            self.code(f"%%writefile {rel}\n" + f.read())

    # ------------------------------------------------------------------ common sections
    def environment(self, gpu="T4"):
        self.md("## 0 · Environment")
        if gpu is None:
            self.code(r"""
import platform, torch
print('python', platform.python_version(), '| torch', torch.__version__)
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f'GPU: {p.name} | {p.total_memory/1e9:.1f} GB | compute capability {p.major}.{p.minor} (not needed by this stage)')
else:
    print('No GPU — fine: this stage runs on the CPU (any Colab runtime works).')
""")
            self._drive_cell()
            return
        note = ("print('Note: the project is tuned for a T4; results remain valid on other GPUs.')" if gpu == "T4" else
                f"print('This stage needs an {gpu}: Runtime → Change runtime type → {gpu} GPU.')")
        self.code(rf"""
import platform, torch
print('python', platform.python_version(), '| torch', torch.__version__)
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f'GPU: {{p.name}} | {{p.total_memory/1e9:.1f}} GB | compute capability {{p.major}}.{{p.minor}}')
    if '{gpu}' not in p.name:
        {note}
else:
    print('No GPU detected: Runtime → Change runtime type → {gpu} GPU.')
""")
        self._drive_cell()

    def _drive_cell(self):
        cell = r"""
# Project location. Google Drive keeps the project between sessions and stages.
import os, sys
USE_DRIVE = True
if USE_DRIVE:
    from google.colab import drive
    drive.mount('/content/drive')
    PROJECT_DIR = '/content/drive/MyDrive/turboquant_project'
else:
    PROJECT_DIR = '/content/turboquant_project'
for sub in ['docs', 'turboquant', 'tests', 'experiments', 'results/figures', 'notebooks']:
    os.makedirs(os.path.join(PROJECT_DIR, sub), exist_ok=True)
os.chdir(PROJECT_DIR)
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)
print('Working in', os.getcwd())
"""
        if self.local:
            cell = cell.replace("USE_DRIVE = True", "USE_DRIVE = False").replace(
                "'/content/turboquant_project'", "os.environ.get('TQ_PROJECT_DIR', '/tmp/tq_nb_test')")
        self.md("Run this cell after every runtime restart: later cells use paths relative to the project folder.")
        self.code(cell)
        self.code("!pip -q install pytest  # numpy, scipy, matplotlib and torch are preinstalled on Colab")

    def require_previous(self, files, stage_name):
        self.code(f"""
# The previous stage must already be in this folder (its notebook writes it).
missing = [f for f in {files!r} if not os.path.exists(f)]
assert not missing, f'Missing {{missing}}: run the {stage_name} notebook first, in this same project folder.'
print('{stage_name} files found.')
""")

    def run_all_tests(self, stage):
        self.code(rf"""
import os, subprocess, sys
r = subprocess.run([sys.executable, '-m', 'pytest', 'tests/', '-q', '-rs', '--color=no', '-p', 'no:cacheprovider',
                    '-W', 'ignore::scipy.integrate.IntegrationWarning'], capture_output=True, text=True)
print(r.stdout[-8000:]); print(r.stderr[-2000:])
summary = [l for l in r.stdout.splitlines() if (' passed' in l or ' failed' in l)][-1:]
os.makedirs('results', exist_ok=True)
with open('results/last_test_summary.txt', 'w') as f:
    f.write((summary[0] if summary else 'no summary line found') + '\n')
assert r.returncode == 0, 'Gate FAILED — do not continue to the next stage'
print('\nAll tests (Stages 1–{stage}): GATE PASSED')
""")

    def run_report(self, module, figures, next_stage):
        figs = ", ".join(repr(f) for f in figures)
        self.code(rf"""
import subprocess, sys
from IPython.display import Image, display
r = subprocess.run([sys.executable, '-m', '{module}'], capture_output=True, text=True)
print(r.stdout); print(r.stderr[-3000:])
assert r.returncode == 0 and 'ALL CHECKS PASS' in r.stdout, 'Report checks failed — do not continue to {next_stage}'
for f in [{figs}]:
    display(Image(filename=f'results/figures/{{f}}'))
""")

    def save(self, name, gpu="T4"):
        nb = nbf.v4.new_notebook(cells=self.cells)
        nb.metadata.update({
            "accelerator": "GPU",
            "colab": {"provenance": [], "gpuType": gpu, "name": name},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "language_info": {"name": "python"},
        })
        nbf.validate(nb)
        out = os.path.join(self.proj, "notebooks", name) if not self.local else f"/tmp/local_{name}"
        os.makedirs(os.path.dirname(out), exist_ok=True)
        nbf.write(nb, out)
        print("wrote", out, "cells:", len(self.cells))
        return out
