"""Generate notebooks/Stage_01_Foundations.ipynb from the tested project files.

Usage: python build_stage1_notebook.py <project_dir> [--local]
--local writes a variant that skips Google Drive (used to execute the notebook in CI).
"""
import os
import sys

import nbformat as nbf

proj = sys.argv[1]
local = "--local" in sys.argv


def read(rel):
    with open(os.path.join(proj, rel)) as f:
        return f.read()


cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))
writefile = lambda rel: code(f"%%writefile {rel}\n" + read(rel))

md(r"""
# TurboQuant · Stage 1 — Foundations
**Paper:** Zandieh, Daliri, Hadian, Mirrokni — *TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate*, arXiv:2504.19874 (ICLR 2026).

This stage builds the three mathematical objects every later stage depends on, and proves each one against the paper before anything is quantized:

| Component | Paper reference | File |
|---|---|---|
| Coordinate distribution of a random unit vector | Lemma 1 | `turboquant/distributions.py` |
| Optimal scalar codebook (continuous Lloyd–Max) | Algorithm 1 setup, Theorem 1 constants, Panter–Dite, entropy remark | `turboquant/codebook.py` |
| Random rotation Π | Algorithm 1 setup | `turboquant/rotation.py` |
| Explicit random streams | (implementation rule) | `turboquant/seeding.py` |

It also writes the Stage 0 documents: `docs/SPEC.md` (what the paper says), `docs/ASSUMPTIONS.md` (every gap and the decision taken), `docs/ROADMAP.md` (stages and gates).

**Gate:** all tests in `tests/` pass on the T4 *and* the verification report prints `ALL CHECKS PASS`. Do not start Stage 2 otherwise.

**Before running:** Runtime → Change runtime type → **T4 GPU**, then Runtime → Run all.
""")

md("## 0 · Environment")
code(r"""
import platform, torch
print('python', platform.python_version(), '| torch', torch.__version__)
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f'GPU: {p.name} | {p.total_memory/1e9:.1f} GB | compute capability {p.major}.{p.minor}')
    if 'T4' not in p.name:
        print('Note: the project is tuned for a T4; results remain valid on other GPUs.')
else:
    print('No GPU detected: Runtime → Change runtime type → T4 GPU.')
    print('Stage 1 still runs on CPU; the 2 GPU-only tests will be skipped.')
""")

drive_cell = r"""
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
if local:
    drive_cell = drive_cell.replace("USE_DRIVE = True", "USE_DRIVE = False").replace(
        "'/content/turboquant_project'", "os.environ.get('TQ_PROJECT_DIR', '/tmp/tq_nb_test')")
md("Run this cell after every runtime restart: all later cells write and read paths relative to the project folder.")
code(drive_cell)
code("!pip -q install pytest  # numpy, scipy, matplotlib and torch are preinstalled on Colab")

md(r"""
## 1 · Stage 0 documents
These three files are the contract for the whole project. `SPEC.md` is extracted from the paper only (no official code exists). `ASSUMPTIONS.md` lists every point the paper leaves open — e.g. the QR sign correction (A1), seed handling (A11), the 2.5-bit arithmetic slip in §4.3 (E1/A12) — each with the decision and the test that checks it.
""")
for rel in ("README.md", "docs/SPEC.md", "docs/ASSUMPTIONS.md", "docs/ROADMAP.md"):
    writefile(rel)

md(r"""
## 2 · Explicit random streams — `seeding.py`
Every random object (Π now, the QJL matrix S in Stage 3, test data) is generated from a seed derived from `(base_seed, purpose)` on a **CPU** generator, then moved to the GPU.
* Same seed ⇒ bit-identical Π on CPU and T4 (tested).
* Different purposes ⇒ independent streams. Algorithm 2 needs S independent of Π, because Theorem 2 applies Lemma 4 *conditionally* on the residual, which depends on Π (ASSUMPTIONS A3).
""")
writefile("turboquant/seeding.py")

md(r"""
## 3 · Lemma 1 — `distributions.py`
For $x$ uniform on $S^{d-1}$, each coordinate has density
$$f_X(x)=\frac{\Gamma(d/2)}{\sqrt{\pi}\,\Gamma((d-1)/2)}\,(1-x^2)^{(d-3)/2},\qquad x\in[-1,1],$$
which tends to $\mathcal N(0,1/d)$. Because $x_j^2\sim\mathrm{Beta}(\tfrac12,\tfrac{d-1}2)$, every quantity the codebook needs has a **closed form** — no sampling, no numerical integration:

* $P(X\le t)=\tfrac12+\tfrac12\,\mathrm{sign}(t)\,I_{t^2}(\tfrac12,\tfrac{d-1}2)$
* $\int_a^b x f_X = \frac{K}{d-1}\big[(1-a^2)^{\frac{d-1}2}-(1-b^2)^{\frac{d-1}2}\big]$
* $\int_0^t x^2 f_X = \frac{\mathrm{sign}(t)}{2d}\,I_{t^2}(\tfrac32,\tfrac{d-1}2)$

All of this runs once, in float64 on the CPU (the T4 is slow at float64; ASSUMPTIONS A10).
""")
writefile("turboquant/distributions.py")

md(r"""
## 4 · Optimal scalar codebook — `codebook.py`
The paper defines the codebook as the solution of the **continuous** 1-D k-means problem
$$C(f_X,b)=\min_{-1\le c_1\le\dots\le c_{2^b}\le1}\sum_i\int_{\frac{c_{i-1}+c_i}2}^{\frac{c_i+c_{i+1}}2}|x-c_i|^2 f_X(x)\,dx ,$$
solved with Lloyd–Max **on the density itself**. Each Lloyd step here is exact: new centroid = $\int_{cell}x f_X / \int_{cell} f_X$ from the closed forms above.

* For $d\ge3$, $f_X$ is log-concave ⇒ the Lloyd fixed point is the unique optimum (ASSUMPTIONS A8).
* $b=0$ returns the single centroid 0 — the MSE stage of Algorithm 2 when the total bit-width is 1 (A9).
* The codebook depends only on $(d,b)$; it is cached and reused for every vector, head and layer.
* Also here: Theorem 1 upper bound $\frac{\sqrt3\pi}{2}4^{-b}$, Theorem 2 bound, Theorem 3 lower bounds, the Panter–Dite formula, and the index entropy (paper: ≈ 3.8 bits at $b=4$).
""")
writefile("turboquant/codebook.py")

md(r"""
## 5 · Random rotation Π — `rotation.py`
The paper: *"generate Π by applying QR decomposition on a random matrix with i.i.d Normal entries."*

Plain Householder QR is **not** uniformly distributed: in this environment, without a correction, coordinate 0 of $\Pi e_1$ came out negative in 100 % of 3,000 draws. Multiplying each column of Q by $\mathrm{sign}(R_{jj})$ (Mezzadri 2007) makes Π exactly Haar, so $\Pi x$ is uniform on the sphere for **every** fixed $x$ — exactly what Lemma 1 and Theorem 1 need (ASSUMPTIONS A1; `test_sign_correction_is_required` keeps this honest).

Π is a global parameter of the quantizer (A2): generated once from a seed in float64 on CPU, then cast to float32 on the GPU.
""")
writefile("turboquant/rotation.py")
writefile("turboquant/__init__.py")

md(r"""
## 6 · Verification tests (the Stage 1 gate)
| File | Checks |
|---|---|
| `test_stage1_distributions.py` | density integrates to 1; variance $=1/d$; CDF, quantile and closed-form moments vs numerical integration; $E|X|$ closed form; Gaussian limit; sampled coordinates follow $f_X$ (KS test on the GPU); CPU/GPU sampling identical |
| `test_stage1_codebook.py` | paper constants (1-bit $\pm\sqrt{2/(\pi d)}$, 2-bit $\pm0.453/\sqrt d,\pm1.51/\sqrt d$, $D_{mse}$ 0.36/0.117/0.03/0.009, entropy ≈ 3.8); Lloyd–Max optimality conditions; cost vs direct integration; local-minimum perturbation test; Theorem 1 upper and Theorem 3 lower bounds; Panter–Dite regime; agreement with Max (1960) Gaussian tables as $d\to\infty$; Monte-Carlo MSE on the GPU |
| `test_stage1_rotation.py` | orthogonality; seed determinism; CPU = GPU; inner products preserved; Haar property for worst-case fixed inputs; sign correction is necessary; entry moments |
""")
for rel in ("tests/conftest.py", "tests/test_stage1_distributions.py", "tests/test_stage1_codebook.py",
            "tests/test_stage1_rotation.py"):
    writefile(rel)
code(r"""
import subprocess, sys
r = subprocess.run([sys.executable, '-m', 'pytest', 'tests/', '-q', '-rs', '--color=no', '-p', 'no:cacheprovider',
                    '-W', 'ignore::scipy.integrate.IntegrationWarning'], capture_output=True, text=True)
print(r.stdout[-8000:]); print(r.stderr[-2000:])
assert r.returncode == 0, 'Stage 1 gate FAILED — do not continue to Stage 2'
print('\nStage 1 tests: GATE PASSED')
""")

md(r"""
## 7 · Verification report
Prints each paper constant next to this implementation's value, checks the Theorem 1 / Theorem 3 sandwich, and draws three figures. Saves `results/stage1_report.json` (with GPU and library versions) for the project record.
""")
code("%%writefile experiments/__init__.py\n\"\"\"Experiment scripts (one per paper experiment); not part of the library.\"\"\"")
writefile("experiments/stage1_report.py")
code(r"""
import subprocess, sys
from IPython.display import Image, display
r = subprocess.run([sys.executable, '-m', 'experiments.stage1_report'], capture_output=True, text=True)
print(r.stdout); print(r.stderr[-3000:])
assert r.returncode == 0 and 'ALL CHECKS PASS' in r.stdout, 'Report checks failed'
for f in ['stage1_lemma1_density.png', 'stage1_codebooks.png', 'stage1_distortion_bounds.png']:
    display(Image(filename=f'results/figures/{f}'))
""")

md(r"""
## 8 · Gate checklist
- [ ] Section 6 prints `GATE PASSED`, with **0 skipped** tests on the T4 (the 2 GPU-only tests run there)
- [ ] Section 7 prints `ALL CHECKS PASS`
- [ ] The figures look right: exact density on top of the samples; centroids denser near 0; our $D_{mse}$ line between the Theorem 3 lower and Theorem 1 upper bounds, through the paper's printed values

When all three hold, share the last lines of the Section 6 output and the Section 7 table, and Stage 2 (Algorithm 1, TurboQuant_mse) starts from this folder.
""")

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata.update({
    "accelerator": "GPU",
    "colab": {"provenance": [], "gpuType": "T4", "name": "Stage_01_Foundations.ipynb"},
    "kernelspec": {"name": "python3", "display_name": "Python 3"},
    "language_info": {"name": "python"},
})
nbf.validate(nb)
out = os.path.join(proj, "notebooks", "Stage_01_Foundations.ipynb") if not local else "/tmp/Stage_01_local.ipynb"
os.makedirs(os.path.dirname(out), exist_ok=True)
nbf.write(nb, out)
print("wrote", out, "cells:", len(cells))
