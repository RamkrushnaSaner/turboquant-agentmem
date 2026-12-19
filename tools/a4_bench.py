"""Scale check of A4's evaluation on CPU: random clustered data shaped like the real memory."""
import sys, time
sys.path.insert(0, sys.argv[1])
import numpy as np, torch
from experiments import agentmem_eval as V, agentmem_formats as F
n, d, m, R = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), 40
rng = np.random.default_rng(0)
att = np.repeat(np.arange(n // 30 + 1), 30)[:n]
repo_of_att = rng.integers(0, R, att.max() + 1)
mem_repo = [f"r{repo_of_att[a]}" for a in att]
q_repo = [f"r{x}" for x in rng.integers(0, R, m)]
centers = rng.standard_normal((R, d))
X = centers[repo_of_att[att]] * 0.5 + rng.standard_normal((n, d)); X /= np.linalg.norm(X, axis=1, keepdims=True)
Q = rng.standard_normal((m, d)); Q /= np.linalg.norm(Q, axis=1, keepdims=True)
labels = {L: [np.sort(rng.choice(np.flatnonzero(np.array(mem_repo) == q_repo[q]), 20, replace=False)) for q in range(m)] for L in ("L1", "L2", "L3")}
t = time.time()
ctx = V.make_context([f"t{a}" for a in att], mem_repo, q_repo, labels, d)
Xt, Qt = torch.as_tensor(X, dtype=torch.float16), torch.as_tensor(Q, dtype=torch.float32)
ctx.Xexact, ctx.Qexact = Xt.numpy(), Q.astype(np.float32)
V.exact_reference(ctx, Xt, Qt)
print(f"context + exact reference {time.time()-t:.1f}s")
for u in (F.Unit("exact"), F.Unit("tq", 3, 0), F.Unit("pq", 3, 0), F.Unit("rabitq", 2, 0)):
    t = time.time(); b = F.build(u, Xt); tb = time.time() - t
    t = time.time(); res = V.evaluate(ctx, b, Qt, torch.device("cpu")); te = time.time() - t
    print(f"{u.key:<14} build {tb:6.1f}s  evaluate {te:6.1f}s  ({te/m*1000:.0f} ms per question)  formats {list(res)}  R@5 {[round(float(r['recall5'].mean()),3) for r in res.values()]}")
