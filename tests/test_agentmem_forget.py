"""The measuring tools of C1 (protocol P3 §1), each against a plain re-implementation on small random data: what a step
did, questions and folds, the policies' features per store, the learned value, budgets and scopes, A4's random orders,
the arms, the search over what is kept, the measures, the intervals; and that nothing of a fold reaches its store."""
import numpy as np
import pytest
import torch

from experiments import agentmem_eval as V
from experiments import agentmem_forget as G

CPU = torch.device("cpu")


def _bash(c):
    return f"Let me see.\n\n<function=bash>\n<parameter=command>{c}</parameter>\n</function>\nOBSERVATION:\n<function=bash> rm"


def _edit(c, p):
    return (f"Now.\n\n<function=str_replace_editor>\n<parameter=command>{c}</parameter>\n<parameter=path>/testbed/{p}"
            "</parameter>\n</function>\nOBSERVATION:\ncat /testbed/zzz.py")


STEPS = [
    (_edit("view", "a/m.py"), 4), (_edit("view", "a/n.py"), 3), (_edit("view", "a"), 2),
    (_bash("cd /testbed && grep -rn \"foo|bar\" --include=\"*.py\" . | head -20"), 2),
    (_bash("cat > /testbed/rep.py << 'EOF'\nimport os; os.system('ls')\nEOF"), 0),
    (_bash("cat > rep2.py << 'EOF'\nprint(1)\nEOF\npython rep2.py"), 1),
    (_bash("cd /testbed && python -m pytest tests/test_a.py -x 2>&1 | tail -20"), 1),
    (_bash("cat /testbed/a/n.py | grep x"), 3), (_bash("sed -n '1,20p' a/m.py"), 4),
    (_bash("sed -i 's/a|b/c/' /testbed/a/z.py"), 5), (_bash("head -5 ./a/z.py"), 4), (_edit("create", "new.py"), 0),
    (_edit("str_replace", "new.py"), 0), (_edit("str_replace", "a/m.py"), 5), (_edit("insert", "a/m.py"), 5),
    ("<function=submit>\n</function>", 0), (_bash("find /testbed -name '*.py' 2>/dev/null"), 2),
    (_bash("echo hi > out.txt"), 0), (_bash("git diff"), 1), (_bash("git grep foo"), 2), (_bash("ls -la && cat setup.cfg"), 3),
    ("I am done.", 0), (_bash("sed -i 's/x/y/' rep.py"), 0), (_bash("python -c \"open('q.py'); x = 1 | 2\""), 1),
    ("str_replace_editor view /testbed/a/n.py", 3), ('{"command": "view", "path": "/testbed/a/n.py"} str_replace_editor', 3)]


def test_kind_of_every_step():
    got = G.attempt_kinds([t for t, _ in STEPS])
    assert got == [k for _, k in STEPS], [(g, k, t[:90]) for g, (t, k) in zip(got, STEPS) if g != k]


# ---------------------------------------------------------------------------------- a small random world
def world(seed=0, n=240, d=16, n_att=40, n_repo=3, n_folds=4, m=30, dtype=np.float16):
    rng = np.random.default_rng(seed)
    task_of_att = rng.integers(0, 25, n_att)
    repo_of_task = rng.integers(0, n_repo, 25)
    fold_of_task = rng.integers(0, n_folds, 25)
    att = np.sort(rng.integers(0, n_att, n))
    att = np.unique(att, return_inverse=True)[1]
    task = task_of_att[att]
    unit = lambda k: (lambda v: v / np.linalg.norm(v, axis=1, keepdims=True))(rng.standard_normal((k, d)))  # noqa: E731
    X = unit(n).astype(dtype)
    text = rng.integers(0, 150, n)
    first = {}
    for i, t in enumerate(text):                                   # equal texts have equal vectors
        X[i] = X[first.setdefault(t, i)]
    start = np.r_[0, np.flatnonzero(np.diff(att)) + 1]
    size = np.diff(np.r_[start, n])
    na = att.max() + 1
    mem = G.Memory(attempt=att.astype(np.int32), repo=repo_of_task[task].astype(np.int32), task=task.astype(np.int32),
                   fold=fold_of_task[task].astype(np.int8), step=(np.arange(n) - np.repeat(start, size)).astype(np.int32),
                   n_steps=np.repeat(size, size).astype(np.int32), chars=rng.integers(1, 3000, n).astype(np.int32),
                   text_id=text.astype(np.int64), kind=rng.integers(0, 6, n).astype(np.int8), report=task.astype(np.int32),
                   solved=(rng.random(na) < 0.4)[att], attempts=np.array([f"a{i:03d}" for i in range(na)], object),
                   repos=[f"r{i}" for i in range(n_repo)]).finish(n_folds)
    R = unit(25).astype(np.float16)
    ok = np.ones(25, bool)
    ok[3] = False
    tasks = np.unique(task)
    qt = rng.choice(tasks, m)
    Q = unit(m).astype(np.float32)
    # a question's group: its task, and the first other task of the same fold in another repository (as in the real data,
    # where tasks of two repositories can share a bug report or a fix)
    other = [next((u for u in tasks if fold_of_task[u] == fold_of_task[t] and repo_of_task[u] != repo_of_task[t]), t) for t in qt]
    own = [np.flatnonzero((task == t) | (task == u)) for t, u in zip(qt, other)]
    assert any((repo_of_task[task[rows]] != repo_of_task[t]).any() for t, rows in zip(qt, own))
    return {"mem": mem, "X": X, "R": R, "ok": ok, "Q": Q, "q_repo": repo_of_task[qt].astype(np.int32),
            "q_fold": fold_of_task[qt].astype(np.int8), "own": own, "F": n_folds, "rng": rng}


def feats(w, only=None):
    return G.Features(w["mem"], w["F"]).compute(w["X"], w["R"], w["ok"], w["Q"], w["q_repo"], w["own"], w["q_fold"], CPU,
                                                only=only, block=37)


@pytest.mark.parametrize("seed", [0, 1])
def test_features_of_every_store_equal_a_plain_loop(seed):
    w = world(seed)
    mem, X = w["mem"], w["X"].astype(np.float64)
    f = feats(w)
    for k in [None, 0, 1, 2, 3]:
        c = f.store(k)
        S = [i for i in range(mem.n) if k is None or mem.fold[i] != k]
        assert np.array_equal(np.flatnonzero(c["in"]), S)
        rep = {i: float(X[i] @ w["R"][mem.report[i]].astype(np.float64)) for i in S if w["ok"][mem.report[i]]}
        med = np.median(list(rep.values()))
        past = [q for q in range(len(w["Q"])) if k is None or w["q_fold"][q] != k]
        use = np.zeros(mem.n)
        for q in past:
            rows = [i for i in S if mem.repo[i] == w["q_repo"][q] and i not in set(w["own"][q].tolist())]
            s = np.round(X[rows] @ w["Q"][q].astype(np.float64) * 2.0**40)
            for rank, (_, i) in enumerate(sorted(zip(-s, rows))[:G.USE_DEPTH], 1):
                use[i] += 1 / rank
        for i in S:
            before = [j for j in S if j < i and mem.repo[j] == mem.repo[i]]
            same = any(mem.text_id[j] == mem.text_id[i] for j in before)
            near = 1.0 if same else max([float(X[i] @ X[j]) for j in before], default=-1.0)
            assert c["identical"][i] == same
            assert c["copies"][i] == pytest.approx(-min(near, 1.0), abs=1e-5)
            assert c["report"][i] == pytest.approx(rep.get(i, med), abs=1e-5)
        np.testing.assert_allclose(c["use"][S], use[S], rtol=1e-6)


def test_features_for_one_store_alone_are_the_same_numbers():
    w = world(2)
    a, b = feats(w).store(1), feats(w, only=1).store(1)
    for name in a:
        assert np.array_equal(a[name][a["in"]], b[name][a["in"]]), name


def test_nothing_of_a_fold_reaches_its_store():
    w = world(3)
    mem, k = w["mem"], 2
    rel = [np.sort(w["rng"].choice(mem.n, 12, replace=False)) for _ in range(20)]
    qr = w["rng"].integers(0, 3, 20)

    def all_orders(w):
        c = feats(w).store(k)
        model = G.fit_value(G.feature_matrix(w["mem"], c), c["in"], w["mem"].repo, qr, rel)
        return {**G.policy_orders(w["mem"], c, model), **G.random_orders(w["mem"], c["in"])}

    a = all_orders(w)
    out = mem.fold == k
    rng = np.random.default_rng(5)
    w2 = {**w, "X": w["X"].copy(), "R": w["R"].copy(), "Q": w["Q"].copy()}
    w2["X"][out] = rng.standard_normal((out.sum(), 16))
    w2["R"][np.setdiff1d(mem.report[out], mem.report[~out])] = 0.5
    w2["Q"][w["q_fold"] == k] = rng.standard_normal(((w["q_fold"] == k).sum(), 16))
    text, kind = mem.text_id.copy(), mem.kind.copy()
    text[out], kind[out] = 10_000, 5
    w2["mem"] = G.Memory(mem.attempt, mem.repo, mem.task, mem.fold, mem.step, mem.n_steps, mem.chars, text, kind, mem.report,
                         mem.solved, mem.attempts, mem.repos).finish(w["F"])
    b = all_orders(w2)
    assert len(a) == 25 and all(np.array_equal(a[x], b[x]) for x in a)
    w3 = {**w, "Q": w["Q"].copy()}                                 # … while a question of another fold does matter
    w3["Q"][w["q_fold"] != k] = rng.standard_normal(((w["q_fold"] != k).sum(), 16))
    assert not np.array_equal(a["use/all"], all_orders(w3)["use/all"])


# ---------------------------------------------------------------------------------- the learned value
def test_learned_value_weights_questions_equally_and_minimises_its_loss():
    w = world(4)
    mem = w["mem"]
    Z = G.feature_matrix(mem, feats(w).store(1))
    inside = mem.fold != 1
    rng = np.random.default_rng(1)
    qr = rng.integers(0, 3, 15)
    rel = [np.sort(rng.choice(np.flatnonzero(mem.repo == r), 6, replace=False)) for r in qr]
    m = G.fit_value(Z, inside, mem.repo, qr, rel)
    rows, y, wt = [], [], []                                        # the same problem written out question by question
    for r, pos in zip(qr, rel):
        p = [i for i in pos if inside[i]]
        o = [i for i in np.flatnonzero(mem.repo == r) if inside[i] and i not in set(pos.tolist())]
        if p and o:
            rows += p + o
            y += [1] * len(p) + [0] * len(o)
            wt += [0.5 / len(p)] * len(p) + [0.5 / len(o)] * len(o)
    y, wt = np.array(y), np.array(wt) / m["questions"]
    assert wt.sum() == pytest.approx(1)
    A = np.column_stack([np.ones(len(rows)), (Z[rows] - m["mean"]) / m["sd"]])
    b = np.r_[m["intercept"], m["beta"]]
    grad = A.T @ (wt * (1 / (1 + np.exp(-A @ b)) - y)) + np.r_[0, G.RIDGE * m["beta"]]
    assert np.abs(grad).max() < 1e-6
    np.testing.assert_allclose(m["mean"], Z[inside].mean(0))
    Z2 = Z.copy()
    Z2[~inside] = 1e6                                               # rows outside the store have no say
    m2 = G.fit_value(Z2, inside, mem.repo, qr, rel)
    assert np.array_equal(m["beta"], m2["beta"])


def test_learned_value_finds_a_planted_signal_and_survives_no_labels():
    w = world(5)
    mem = w["mem"]
    Z = G.feature_matrix(mem, feats(w).store(None))
    rows = [np.flatnonzero((mem.repo == r) & (mem.kind == 5)) for r in (0, 1, 2)]
    m = G.fit_value(Z, np.ones(mem.n, bool), mem.repo, np.arange(3), rows)
    v = G.apply_value(Z, m)
    assert v[mem.kind == 5].min() > v[mem.kind != 5].max()
    m0 = G.fit_value(Z, np.ones(mem.n, bool), mem.repo, np.arange(3), [np.zeros(0, int)] * 3)
    assert m0["questions"] == 0 and not m0["beta"].any()


# ---------------------------------------------------------------------------------- budgets, scopes, A4's orders
def test_every_policy_keeps_exactly_its_budget_and_smaller_stores_are_nested():
    w = world(6)
    mem = w["mem"]
    c = feats(w).store(0)
    model = G.fit_value(G.feature_matrix(mem, c), c["in"], mem.repo, np.array([0]), [np.flatnonzero(mem.repo == 0)[:5]])
    size = int(c["in"].sum())
    pos = {**G.policy_orders(mem, c, model), **G.random_orders(mem, c["in"])}
    pos["solved"] = G.solved_first(mem, pos["kind/all"], c["in"])
    assert len(pos) == 26
    for a, p in pos.items():
        last = None
        for f in G.FRACTIONS:
            k = G.kept(p, size, f)
            assert not k[~c["in"]].any()
            if a.startswith("random-attempts"):
                assert 0 <= int(f * size) - k.sum() < mem.n_steps.max()
                for t in np.unique(mem.attempt[c["in"]]):           # whole attempts only
                    assert len(set(k[mem.attempt == t])) == 1
            else:
                assert k.sum() == int(np.floor(f * size)), (a, f)
            assert last is None or not (k & ~last).any()
            last = k
    v = c["kind"]
    k = G.kept(pos["kind/all"], size, 1 / 4)
    assert v[k].min() >= v[c["in"] & ~k].max()                      # the best values, whatever the repository
    k = G.kept(pos["kind/repo"], size, 1 / 4)
    for r in range(3):
        here = c["in"] & (mem.repo == r)
        assert abs(k[here].mean() - 1 / 4) <= 1.5 / here.sum() + 0.02
        if k[here].any() and (here & ~k).any():
            assert v[here & k].min() >= v[here & ~k].max()
    k = G.kept(pos["kind/att"], size, 1 / 2)
    for t in np.unique(mem.attempt[c["in"]]):
        here = mem.attempt == t
        assert abs(k[here].sum() - here.sum() / 2) <= 1.01
        if k[here].any() and (~k[here]).any():
            assert v[here & k].min() >= v[here & ~k].max()
    s = G.kept(pos["solved"], size, 1 / 4)
    assert mem.solved[s].all() or not (mem.solved & c["in"] & ~s).any()


def test_random_attempts_are_a4s_orders():
    w = world(7)
    mem = w["mem"]
    ctx = V.make_context(mem.attempts[mem.attempt], [mem.repos[r] for r in mem.repo], ["r0"],
                         {L: [np.zeros(0, np.int32)] for L in V.LABELS}, 16)
    T = V.kept_attempts(ctx, {"fixed": 0, "per_memory": 4 * 16 + 8})
    pos = G.random_orders(mem, np.ones(mem.n, bool))
    for o in range(5):
        for f in G.FRACTIONS:
            theirs = ctx.order_rank[o] < T[o, V.BUDGETS.index(f)]
            assert np.array_equal(G.kept(pos[f"random-attempts#{o}"], mem.n, f), theirs)


# ---------------------------------------------------------------------------------- search and arms
@pytest.mark.parametrize("prefix", [5, 4096])
@pytest.mark.parametrize("fold", [None, 1])
def test_search_over_what_is_kept_equals_a_plain_ranking(prefix, fold):
    w = world(8)
    mem, X = w["mem"], w["X"]
    inside = np.ones(mem.n, bool) if fold is None else mem.fold != fold
    pos = G.random_orders(mem, inside)
    pos = {a: pos[a] for a in ("random-attempts#1", "random-steps#0", "random-steps#3")}
    got = G.ranked_pools(X, w["Q"], mem, w["q_repo"], fold, pos, G.FRACTIONS, CPU, 12, prefix=prefix)
    assert len(got) == 1 + 3 * 4
    for (a, f), (top, val) in got.items():
        k = inside if a == "everything" else G.kept(pos[a], int(inside.sum()), f)
        for q in range(len(w["Q"])):
            rows = np.flatnonzero(k & (mem.repo == w["q_repo"][q]))
            s = np.round(X[rows].astype(float) @ w["Q"][q].astype(float) * 2.0**40) / 2.0**40
            ref = [r for _, r in sorted(zip(-s, rows))][:12]
            assert [r for r in top[q] if r >= 0] == ref and (top[q][len(ref):] == -1).all(), (a, f, q)
            assert np.allclose(val[q][:len(ref)], np.sort(s)[::-1][:12])


@pytest.mark.parametrize("arm", G.ARMS)
def test_arms_equal_a_plain_walk(arm):
    w = world(9, n=400)
    mem, X = w["mem"], w["X"]
    pool, score = G.ranked_pools(X, w["Q"], mem, w["q_repo"], 0, {}, G.FRACTIONS, CPU, G.POOL)[("everything", 1.0)]
    top, depth = G.take(arm, pool, score, mem, X)
    from experiments.stage_c1 import plain_ranking, plain_take

    for q in range(len(w["Q"])):
        ref, _ = plain_take({"mem": mem}, X, plain_ranking({"mem": mem}, X, w["Q"][q], w["q_repo"][q], 0), arm)
        got = [int(r) for r in top[q] if r >= 0]
        assert got == ref, (arm, q)
        assert [int(pool[q][i - 1]) for i in depth[q] if i > 0] == got
        if arm.startswith("att"):
            assert np.bincount(mem.attempt[got]).max() <= int(arm[-1])
        if arm in ("text", "att2", "att1", "task1"):
            assert len(set(mem.text_id[got])) == len(got)
        if arm == "task1":
            assert len(set(mem.task[got])) == len(got)
    if arm == "att1":
        assert (depth[:, 4] >= 5).all() or (depth[:, 4] == 0).any()


def test_mmr_prefers_a_different_memory_when_asked():
    X = np.array([[1, 0], [0.999, 0.0447], [0.6, 0.8]], np.float64)
    mem = type("M", (), {"attempt": np.arange(3), "text_id": np.arange(3), "task": np.arange(3)})
    pool, score = np.array([[0, 1, 2]]), np.array([[0.95, 0.94, 0.80]])
    assert G.take("mmr90", pool, score, mem, X)[0][0, :3].tolist() == [0, 1, 2]
    assert G.take("mmr50", pool, score, mem, X)[0][0, :3].tolist() == [0, 2, 1]


def test_measures_equal_a_plain_count():
    w = world(10)
    mem, rng = w["mem"], np.random.default_rng(3)
    labels = {L: [np.sort(rng.choice(mem.n, rng.integers(0, 40), replace=False)).astype(np.int32) for _ in range(12)] for L in G.LABELS}
    J = G.Judge(labels, mem.n)
    top = np.stack([rng.choice(mem.n, 10, replace=False) for _ in range(12)])
    top[3, 4:], top[5, :] = -1, -1
    depth = np.where(top >= 0, np.arange(1, 11) * 2, 0)
    got = J.measure(np.arange(12), top, depth, mem.attempt)
    for q in range(12):
        t = [r for r in top[q] if r >= 0]
        hit = lambda k, L: float(any(r in set(labels[L][q].tolist()) for r in t[:k]))  # noqa: E731
        useful = {mem.attempt[r] for r in t[:5] if r in set(labels["L1"][q].tolist())}
        want = [hit(1, "L1"), hit(5, "L1"), hit(10, "L1"), hit(5, "L2"), hit(5, "L3"), len(useful),
                len({mem.attempt[r] for r in t[:5]}), 10 if len(t) >= 5 else 0]
        assert got[q].tolist() == want
    cut = G.drop_fold(labels, np.zeros(12, np.int8), mem.fold)
    assert all((mem.fold[r] != 0).all() for r in cut["L1"]) and sum(map(len, cut["L1"])) < sum(map(len, labels["L1"]))


# ---------------------------------------------------------------------------------- questions, folds, intervals
def test_new_questions_one_per_group_and_whole_groups_in_a_fold():
    n = 60
    ids = [f"r__r.c.t{i:03d}" for i in range(n)]
    reports = [f"report number {i} is long enough to be used" for i in range(n)]
    reports[7] = reports[6]                                         # one group
    reports[9] = "short"
    tasks = {t: {"repo": "r__r", "files": ["a.py"] if i != 11 else [], "patch_sha": f"p{i}"} for i, t in enumerate(ids)}
    att = {"key": [], "traj_id": [], "instance_id": [], "in_tasks": [], "report": [], "report_sha": []}
    for i, t in enumerate(ids):
        for a in (1, 0):
            att["key"].append(f"{i}-{a}")
            att["traj_id"].append(f"{t}.{a}")
            att["instance_id"].append(t)
            att["in_tasks"].append(True)
            att["report"].append(reports[i] if a == 0 else reports[i] + " again")
            att["report_sha"].append(reports[i])
    held = set(ids[40:])
    qs, fold, groups = G.new_questions(att, tasks, set(ids[:40]), n_folds=5)
    assert len(fold) == 39 and len(qs) == 37                         # 6+7 joined; 9 too short; 11 names no file
    assert sorted(np.bincount(list(fold.values()))) == [7, 8, 8, 8, 8]
    assert not held & {q["instance_id"] for q in qs} and groups[ids[6]] == groups[ids[7]]
    for q in qs:
        assert q["traj_id"].endswith(".0") and q["text"] == reports[ids.index(q["instance_id"])] and q["fold"] == fold[q["group"]]
    again = G.new_questions(att, tasks, set(ids[:40]), n_folds=5)
    assert again[0] == qs and again[1] == fold


def test_intervals():
    rng = np.random.default_rng(0)
    repo = np.repeat(np.arange(20), 30)
    d = rng.normal(0.1, 0.3, 600)
    b = G.boot(d, repo)
    se = d.std() / np.sqrt(600)
    assert b["diff"] == pytest.approx(d.mean()) and b["lo"] == pytest.approx(d.mean() - 1.96 * se, abs=0.004)
    shift = rng.normal(0, 0.3, 20)[repo]                              # questions of a repository move together
    wide = G.boot(d + shift, repo)
    assert wide["hi_repo"] - wide["lo_repo"] > 2 * (wide["hi"] - wide["lo"])
    a, r = np.full(600, 0.5), np.full(600, 0.3)
    s = G.boot_share(r + 0.12, r, a, repo)
    assert s["share"] == pytest.approx(0.6) and s["lo"] == pytest.approx(0.6) and s["hi_repo"] == pytest.approx(0.6)
