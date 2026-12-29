"""AgentMem Phase 3 · C1 — the measuring tools (protocol docs/AGENTMEM_P3_PROTOCOL.md §1).

* new questions: one per group of tasks in the memory, split into folds; a fold's own memories leave the store first;
* arms: ways to take 5 (10) memories from a ranked list so that they come from different attempts;
* policies: values that decide which memories are kept, from what the agent had when it stored them;
* evaluation: exact search within the repository over what a policy keeps.

Nothing that decides what is kept receives the evaluation questions of its fold, their labels or the memories of their
tasks: `Features` for a fold are computed from the store S_k (columns of the fold are left out), and check 6 of the
stage replaces all of that by noise and compares.
"""
from __future__ import annotations

import hashlib
import random
import re
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from . import agentmem_data as D
from . import swesmith as sw
from .agentmem_formats import BASE_SEED, derive_seed

SEED = BASE_SEED
N_FOLDS = 10
FRACTIONS = (1 / 2, 1 / 4, 1 / 8, 1 / 16)
FRACTION_NAMES = ("1/2", "1/4", "1/8", "1/16")
N_RANDOM = 5
POLICIES = ("copies", "kind", "report", "use", "learned")
SCOPES = ("all", "repo", "att")
ARMS = ("plain", "text", "att2", "att1", "task1", "mmr90", "mmr70", "mmr50")
POOL, MMR_POOL, TAKE = 200, 50, 10
USE_DEPTH = 100
RIDGE = 1e-3
N_CV = 5
LABELS = D.LABELS
FEATURES = ("copies", "report", "log_use", "kind1", "kind2", "kind3", "kind4", "kind5", "position", "log_steps",
            "log_chars", "identical")


# ---------------------------------------------------------------------------------- questions and folds
def new_questions(att: dict, tasks: dict, mem_tasks: set, seed: int = SEED, n_folds: int = N_FOLDS) -> tuple:
    """(questions, fold of every group in the memory). One question per group by A3's rule; all groups get a fold."""
    groups = D.group_tasks(att, tasks)
    first = D.first_attempts(att)
    members = defaultdict(list)
    for t, g in groups.items():
        members[g].append(t)
    mine = sorted({groups[t] for t in mem_tasks})
    order = list(mine)
    random.Random(derive_seed(seed, "c1-folds")).shuffle(order)
    fold = {g: i % n_folds for i, g in enumerate(order)}
    qs = []
    for g in mine:
        elig = sorted(t for t in members[g] if t in mem_tasks and len(att["report"][first[t]]) >= D.MIN_REPORT_CHARS
                      and tasks[t]["files"])
        if not elig:
            continue
        t = elig[0]
        j = first[t]
        qs.append({"qid": len(qs), "instance_id": t, "repo": tasks[t]["repo"], "files": list(tasks[t]["files"]),
                   "traj_id": att["traj_id"][j], "group": g, "fold": fold[g], "text": att["report"][j]})
    return qs, fold, groups


def drop_fold(labels: dict, q_fold: np.ndarray, m_fold: np.ndarray) -> dict:
    """Labels of the new questions restricted to their store S_k (memories of the question's own fold removed)."""
    return {L: [np.asarray(r, np.int32)[m_fold[np.asarray(r, np.int64)] != q_fold[i]] for i, r in enumerate(per_q)]
            for L, per_q in labels.items()}


# ---------------------------------------------------------------------------------- what a step did
_BASH = re.compile(r"<function=bash>(?P<body>.*?)(?:</function>|$)", re.S)
_CMD = re.compile(r"<parameter=command>\s*(.*?)\s*</parameter>", re.S)
_HEREDOC = re.compile(r"<<-?\s*(['\"]?)(\w+)\1(?P<rest>[^\n]*)\n.*?(?:\n\s*\2\s*(?=\n|$)|$)", re.S)
_QUOTED = re.compile(r"'[^']*'|\"(?:\\.|[^\"\\])*\"", re.S)
_SPLIT = re.compile(r"&&|\|\||[;|\n]")
_REDIRECT = re.compile(r"(?<![0-9&])>>?\s*(?!&)(['\"]?)([^\s'\"<>&]+)\1")
_FILE = re.compile(r"(?<![\w./-])((?:[\w.-]*/)*[\w-][\w.-]*\.\w+)(?![\w/])")
_SEARCHERS = {"grep", "egrep", "fgrep", "rg", "ag", "find", "ls", "tree", "locate", "wc", "which"}
_READERS = {"cat", "head", "tail", "nl", "less", "more"}
_NEUTRAL = {"cd", "export", "source", "echo", "printf", "true", "pwd", "set", "clear", "sleep", "sort", "uniq", "xargs", "tee",
            "cut", "tr", "column", "."}


def _clean(p: str) -> str:
    return sw._rel(p[2:] if p.startswith("./") else p)


def shell_facts(cmd: str) -> dict:
    """What a shell command does: {"edited", "viewed", "created": sets of files, "search", "run": bool}. Heredoc bodies
    and separators inside quotes are dropped; the command is cut at &&, ||, ;, | and line ends; each piece is read by its first word."""
    out = {"edited": set(), "viewed": set(), "created": set(), "search": False, "run": False}
    cmd = _HEREDOC.sub(lambda m: " " + m["rest"] + "\n", cmd)
    cmd = _QUOTED.sub(lambda m: re.sub(r"[|;&<>\n]", " ", m[0]), cmd)
    for piece in _SPLIT.split(cmd):
        made = {_clean(m[2]) for m in _REDIRECT.finditer(piece) if m[2] != "/dev/null"}
        words = [w for w in _REDIRECT.sub(" ", piece).strip().lstrip("(").split() if not re.fullmatch(r"\w+=\S*", w)]
        out["created"] |= {p for p in made if "." in p.rsplit("/", 1)[-1]}
        if not words:
            continue
        w, args = words[0].rsplit("/", 1)[-1], " ".join(words[1:])
        files = {_clean(p) for p in _FILE.findall(args)}
        if w == "sed" and re.search(r"(?:^|\s)-\w*i", args):
            out["edited"] |= files
        elif w == "tee":
            out["created"] |= files
        elif w in _READERS or w == "sed":
            out["viewed"] |= files
        elif w in _SEARCHERS or (w == "git" and args.startswith("grep")):
            out["search"] = True
        elif w not in _NEUTRAL:
            out["run"] = True
    out["viewed"] -= out["edited"]
    return out


def action_part(text: str) -> str:
    """The thought and action of a memory's text (before its observation)."""
    return text.split("\nOBSERVATION:", 1)[0]


def editor_ops(action: str) -> list:
    """[(command, path)] of the editor calls in an action (command-line, XML or JSON form)."""
    if "str_replace_editor" not in action:
        return []
    ops = [(m["cmd"], sw._rel(m["path"])) for m in sw._LINE.finditer(action)]
    for b in sw._XML.finditer(action):
        c, p = sw._XCMD.search(b["body"]), sw._XPATH.search(b["body"])
        if c and p:
            ops.append((c.group(1), sw._rel(p.group(1))))
    if not ops:
        c, p = sw._JCMD.search(action), sw._JPATH.search(action)
        if c and p:
            ops.append((c.group(1), sw._rel(p.group(1))))
    return ops


def shell_command(action: str) -> str:
    b = _BASH.search(action)
    if not b:
        return ""
    c = _CMD.search(b["body"])
    return c.group(1) if c else b["body"].strip()


def attempt_kinds(texts: list) -> list:
    """Kind (0–5, protocol §1.4) of every step of one attempt, in order. A file counts as created when the attempt made
    it (the editor's `create`, or a shell redirection into it); editing such a file is not editing an existing one."""
    acts = [action_part(t) for t in texts]
    ops = [editor_ops(a) for a in acts]
    sh = [shell_facts(c) if (c := shell_command(a)) else None for a in acts]
    edit = ("str_replace", "insert", "undo_edit")
    created = {p for o in ops for c, p in o if c == "create"} | {p for f in sh if f for p in f["created"]}
    edited = ({p for o in ops for c, p in o if c in edit} | {p for f in sh if f for p in f["edited"]}) - created
    out = []
    for o, f in zip(ops, sh):
        k = 0
        for cmd, p in o:
            if cmd in edit and p not in created:
                k = max(k, 5)
            elif cmd == "view":
                k = max(k, 2 if "." not in p.rsplit("/", 1)[-1] else 4 if p in edited else 3)
        if f:
            k = max(k, 5 if f["edited"] - created else 0, (4 if f["viewed"] & edited else 3) if f["viewed"] else 0,
                    2 if f["search"] else 0, 1 if f["run"] else 0)
        out.append(k)
    return out


# ---------------------------------------------------------------------------------- the memory's columns
@dataclass
class Memory:
    """Per memory (row order of A3): codes and facts known when it was stored. `solved` is used by the separately
    reported `solved-first` only."""
    attempt: np.ndarray
    repo: np.ndarray
    task: np.ndarray
    fold: np.ndarray
    step: np.ndarray
    n_steps: np.ndarray
    chars: np.ndarray
    text_id: np.ndarray
    kind: np.ndarray
    report: np.ndarray                   # index into the distinct bug reports
    solved: np.ndarray
    attempts: np.ndarray                 # attempt ids, sorted (attempt codes index them, as A4's context)
    repos: list
    rows_of_repo: list = field(default_factory=list)
    earlier_same: np.ndarray | None = None   # (n, folds) identical texts earlier in the same repository, per fold

    @property
    def n(self) -> int:
        return len(self.repo)

    def finish(self, n_folds: int) -> "Memory":
        order = np.argsort(self.repo, kind="stable")
        cuts = np.searchsorted(self.repo[order], np.arange(len(self.repos) + 1))
        self.rows_of_repo = [order[a:b] for a, b in zip(cuts[:-1], cuts[1:])]
        same = np.zeros((self.n, n_folds), np.int32)
        key = self.repo.astype(np.int64) * (int(self.text_id.max()) + 1) + self.text_id
        o = np.argsort(key, kind="stable")                       # rows ascending inside each (repository, text)
        ks = key[o]
        start = np.r_[0, np.flatnonzero(np.diff(ks)) + 1, len(ks)]
        for a, b in zip(start[:-1], start[1:]):
            if b - a > 1:
                rows = o[a:b]
                hot = np.zeros((b - a, n_folds), np.int32)
                hot[np.arange(b - a), self.fold[rows]] = 1
                same[rows] = np.cumsum(hot, axis=0) - hot
        self.earlier_same = same
        return self


def text_codes(texts) -> np.ndarray:
    h = np.array([hashlib.sha1(t.encode()).digest()[:16] for t in texts], dtype="S16")
    return np.unique(h, return_inverse=True)[1].astype(np.int64)


# ---------------------------------------------------------------------------------- features (query-blind)
class Features:
    """What the policies are computed from, for every store at once: `neighbour[:, f]` = largest cosine to an earlier
    memory of the same repository that belongs to fold f; `use[:, k]` = Σ 1/rank over the past questions of store S_k
    (last column: the full store). `store(k)` gives the columns of one store."""

    def __init__(self, mem: Memory, n_folds: int):
        self.mem, self.F = mem, n_folds
        self.neighbour = np.full((mem.n, n_folds), -1.0, np.float32)
        self.report = np.zeros(mem.n, np.float32)
        self.use = np.zeros((mem.n, n_folds + 1), np.float32)

    def compute(self, X: np.ndarray, R: np.ndarray, report_ok: np.ndarray, Q: np.ndarray, q_repo: np.ndarray,
                q_group_rows, q_fold: np.ndarray, device, only: int | None = None, block: int = 2048, log=None):
        """X (n, d) memories; R (reports, d) bug reports; Q (m, d) the new questions, which are the past questions of
        the stores that hold their tasks; q_group_rows[i]: memory rows of question i's own group (never its past
        use; a group can span repositories, and question i searches its own repository only). only: fold k whose store
        alone is wanted."""
        import torch

        mem = self.mem
        for r, rows in enumerate(mem.rows_of_repo):
            if not len(rows):
                continue
            Xr = torch.as_tensor(np.asarray(X[rows]), device=device).float()
            nr = len(rows)
            fold = mem.fold[rows]
            # the bug report of the memory's own attempt
            rep = R[mem.report[rows]].astype(np.float32)
            self.report[rows] = (Xr * torch.as_tensor(rep, device=device)).sum(1).cpu().numpy()
            # the nearest earlier memory, per fold
            by_fold = [torch.as_tensor(np.flatnonzero(fold == f), device=device) for f in range(self.F)]
            idx = torch.arange(nr, device=device)
            nb = torch.full((nr, self.F), -1.0, device=device)
            for s in range(0, nr, block):
                e = min(nr, s + block)
                sims = Xr[s:e] @ Xr[:e].T
                sims.masked_fill_(idx[None, :e] >= idx[s:e, None], -1.0)
                for f, cols in enumerate(by_fold):
                    c = cols[cols < e]
                    if len(c):
                        nb[s:e, f] = sims[:, c].max(1).values
            self.neighbour[rows] = nb.cpu().numpy()
            # past use
            qi = np.flatnonzero(q_repo == r)
            if len(qi):
                self._use(Xr, rows, fold, qi, Q, q_group_rows, q_fold, device, only)
        bad = ~report_ok[mem.report]
        self.no_report = bad
        return self

    def _use(self, Xr, rows, fold, qi, Q, q_group_rows, q_fold, device, only):
        import torch

        pos = {int(m): j for j, m in enumerate(rows)}
        fold_t = torch.as_tensor(fold, device=device)
        nr = len(rows)
        total = np.zeros((nr, self.F + 1))
        Xd = Xr.double()
        for s in range(0, len(qi), 128):
            qq = qi[s:s + 128]
            S = snap(torch.as_tensor(Q[qq], device=device).double() @ Xd.T)
            for j, q in enumerate(qq):
                own = [pos[m] for m in map(int, q_group_rows[q]) if m in pos]
                if own:
                    S[j, torch.as_tensor(own, device=device)] = -torch.inf
            for k in (range(self.F + 1) if only is None else (only,)):
                keep = np.flatnonzero(q_fold[qq] != k)             # past questions of store S_k
                if not len(keep):
                    continue
                T = S[torch.as_tensor(keep, device=device)]
                if k < self.F:
                    T = T.masked_fill(fold_t[None, :] == k, -torch.inf)
                v, i = torch.sort(T, dim=1, descending=True, stable=True)
                v, i = v[:, :USE_DEPTH].cpu().numpy(), i[:, :USE_DEPTH].cpu().numpy()
                w = np.where(np.isfinite(v), 1.0 / np.arange(1, v.shape[1] + 1), 0.0)
                total[:, k] += np.bincount(i.ravel(), w.ravel(), minlength=nr)      # on the CPU: a fixed order of sums
        self.use[rows] = total

    def store(self, k: int | None) -> dict:
        """The columns for store S_k (None: everything). `in` marks its memories; other rows hold no meaning."""
        mem = self.mem
        inside = np.ones(mem.n, bool) if k is None else mem.fold != k
        other = [f for f in range(self.F) if f != k]
        identical = mem.earlier_same[:, other].sum(1) > 0
        near = self.neighbour[:, other].max(1)
        near = np.where(identical, 1.0, np.minimum(near, 1.0)).astype(np.float64)
        rep = self.report.astype(np.float64).copy()
        ok = inside & ~self.no_report
        rep[self.no_report] = np.median(rep[ok]) if ok.any() else 0.0
        return {"in": inside, "copies": -near, "identical": identical, "report": rep,
                "use": self.use[:, self.F if k is None else k].astype(np.float64), "kind": mem.kind.astype(np.float64)}


def feature_matrix(mem: Memory, col: dict) -> np.ndarray:
    """(n, 12) in the order of FEATURES."""
    kinds = np.stack([(mem.kind == c).astype(np.float64) for c in range(1, 6)], axis=1)
    return np.column_stack([col["copies"], col["report"], np.log1p(col["use"]), kinds,
                            mem.step / np.maximum(mem.n_steps - 1, 1), np.log(mem.n_steps), np.log1p(mem.chars),
                            col["identical"].astype(np.float64)])


# ---------------------------------------------------------------------------------- the learned value
def fit_value(Z: np.ndarray, inside: np.ndarray, repo: np.ndarray, q_repo: np.ndarray, rel: list, ridge: float = RIDGE,
              iters: int = 50) -> dict:
    """Weighted logistic regression separating relevant from other memories of the same repository. rel: relevant rows
    per tuning question. Each question with both kinds in the store weighs 1: half on its relevant memories, half on the
    others. Returns {"mean", "sd", "beta", "intercept", "questions"}."""
    n = len(inside)
    size = np.bincount(repo[inside], minlength=int(max(repo.max(), q_repo.max() if len(q_repo) else 0)) + 1)
    pos, base, minus = np.zeros(n), np.zeros(len(size)), np.zeros(n)
    used = 0
    for q, rows in enumerate(rel):
        rows = np.asarray(rows, np.int64)
        rows = rows[inside[rows]]
        others = size[q_repo[q]] - len(rows)
        if not len(rows) or others <= 0:
            continue
        used += 1
        pos[rows] += 0.5 / len(rows)
        base[q_repo[q]] += 0.5 / others
        minus[rows] += 0.5 / others
    neg = np.where(inside, base[repo] - minus, 0.0)
    neg = np.maximum(neg, 0.0)
    keep = inside & (pos + neg > 0)
    mu, sd = Z[inside].mean(0), Z[inside].std(0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    p = Z.shape[1]
    if not used:
        return {"mean": mu, "sd": sd, "beta": np.zeros(p), "intercept": 0.0, "questions": 0}
    A = np.column_stack([np.ones(int(keep.sum())), (Z[keep] - mu) / sd])
    wp, wn = pos[keep] / used, neg[keep] / used
    pen = np.r_[0.0, np.full(p, ridge)]
    b = np.zeros(p + 1)

    def loss(b):
        e = A @ b
        return float((wp * np.logaddexp(0, -e) + wn * np.logaddexp(0, e)).sum() + 0.5 * (pen * b * b).sum())

    cur = loss(b)
    for _ in range(iters):
        e = A @ b
        s = 1.0 / (1.0 + np.exp(-np.clip(e, -500, 500)))
        g = A.T @ ((wp + wn) * s - wp) + pen * b
        H = (A * ((wp + wn) * s * (1 - s))[:, None]).T @ A + np.diag(pen + 1e-12)
        d = np.linalg.solve(H, g)
        t = 1.0
        while t > 1e-6 and loss(b - t * d) > cur:                      # Newton with halving: always goes down
            t /= 2
        new = loss(b - t * d)
        b, done = b - t * d, cur - new < 1e-12
        cur = new
        if done:
            break
    return {"mean": mu, "sd": sd, "beta": b[1:], "intercept": float(b[0]), "questions": used}


def apply_value(Z: np.ndarray, m: dict) -> np.ndarray:
    return (Z - m["mean"]) / m["sd"] @ m["beta"] + m["intercept"]


# ---------------------------------------------------------------------------------- from a value to an order
def _ties(n: int, name: str) -> np.ndarray:
    return np.random.default_rng(derive_seed(SEED, f"c1-ties-{name}")).random(n)


def rank_in_group(value: np.ndarray, ties: np.ndarray, group: np.ndarray) -> tuple:
    """(rank of each row in its group by descending value, group size)."""
    o = np.lexsort((ties, -value, group))
    g = group[o]
    start = np.r_[0, np.flatnonzero(np.diff(g)) + 1]
    size = np.diff(np.r_[start, len(g)])
    r = np.arange(len(g)) - np.repeat(start, size)
    rank, sz = np.empty(len(g), np.int64), np.empty(len(g), np.int64)
    rank[o], sz[o] = r, np.repeat(size, size)
    return rank, sz


def keep_order(mem: Memory, inside: np.ndarray, value: np.ndarray, scope: str, name: str) -> np.ndarray:
    """(n,) int32 position of every memory in the order in which the policy keeps them (0 = kept longest); memories
    outside the store get n. Keeping the fraction f = positions below ⌊f·|S|⌋, so smaller stores are nested."""
    rows = np.flatnonzero(inside)
    v, t = value[rows], _ties(mem.n, name)[rows]
    if scope == "all":
        key = -v
    elif scope == "repo":
        r, s = rank_in_group(v, t, mem.repo[rows])
        key = (r + 0.5) / s
    elif scope == "att":
        r, s = rank_in_group(v, t, mem.attempt[rows])
        u = np.random.default_rng(derive_seed(SEED, "c1-attempt-offset")).random(len(mem.attempts))
        key = (r + u[mem.attempt[rows]]) / s
    else:
        raise ValueError(scope)
    out = np.full(mem.n, mem.n, np.int32)
    out[rows[np.lexsort((t, key))]] = np.arange(len(rows), dtype=np.int32)
    return out


def random_attempts_order(mem: Memory, inside: np.ndarray, attempt_rank: np.ndarray) -> np.ndarray:
    """Whole attempts in A4's order: position = memories kept once the attempt is in, minus one."""
    size = np.bincount(mem.attempt[inside], minlength=len(mem.attempts))
    o = np.argsort(attempt_rank, kind="stable")
    end = np.empty(len(size), np.int64)
    end[o] = np.cumsum(size[o])
    return np.where(inside, end[mem.attempt] - 1, mem.n).astype(np.int32)


def attempt_orders(n_attempts: int) -> np.ndarray:
    """(5, attempts) rank of every attempt in A4's five orders (agentmem_eval.make_context)."""
    out = np.empty((N_RANDOM, n_attempts), np.int64)
    for o in range(N_RANDOM):
        perm = np.random.default_rng(derive_seed(SEED, f"a4-order-{o}")).permutation(n_attempts)
        out[o, perm] = np.arange(n_attempts)
    return out


def kept(position: np.ndarray, size: int, f: float) -> np.ndarray:
    return position < int(np.floor(f * size + 1e-9))


def random_orders(mem: Memory, inside: np.ndarray) -> dict:
    ranks = attempt_orders(len(mem.attempts))
    out = {f"random-attempts#{o}": random_attempts_order(mem, inside, ranks[o]) for o in range(N_RANDOM)}
    for s in range(N_RANDOM):
        v = np.random.default_rng(derive_seed(SEED, f"c1-random-steps-{s}")).random(mem.n)
        out[f"random-steps#{s}"] = keep_order(mem, inside, v, "all", f"random-steps-{s}")
    return out


def policy_values(mem: Memory, col: dict, model: dict | None) -> dict:
    v = {p: col[p] for p in ("copies", "kind", "report", "use")}
    if model is not None:
        v["learned"] = apply_value(feature_matrix(mem, col), model)
    return v


def policy_orders(mem: Memory, col: dict, model: dict | None, scopes=SCOPES) -> dict:
    return {f"{p}/{s}": keep_order(mem, col["in"], v, s, p) for p, v in policy_values(mem, col, model).items()
            for s in scopes}


def solved_first(mem: Memory, position: np.ndarray, inside: np.ndarray) -> np.ndarray:
    """Solved attempts before unsolved ones, each in the given order (not judged: the labels count solved attempts)."""
    rows = np.flatnonzero(inside)
    out = np.full(mem.n, mem.n, np.int32)
    out[rows[np.lexsort((position[rows], ~mem.solved[rows]))]] = np.arange(len(rows), dtype=np.int32)
    return out


# ---------------------------------------------------------------------------------- arms: different attempts
def take_capped(pool: np.ndarray, text: np.ndarray, group: np.ndarray, cap: int, k: int = TAKE) -> tuple:
    """Greedy: walk each ranked list pool (m, P) (rows, −1 = none), skip identical texts and rows whose group already
    has `cap` taken (cap 0: no limit; text None: texts are not compared). Returns (rows (m, k), depth (m, k)): the
    1-based place in the list of each taken row, 0 where none."""
    m, P = pool.shape
    out, depth = np.full((m, k), -1, np.int64), np.zeros((m, k), np.int64)
    n = np.zeros(m, np.int64)
    t_taken, g_taken = np.full((m, k), -1, np.int64), np.full((m, k), -1, np.int64)
    lines = np.arange(m)
    for j in range(P):
        row = pool[:, j]
        ok = (row >= 0) & (n < k)
        safe = np.maximum(row, 0)
        if text is not None:
            t = text[safe]
            ok &= ~(t_taken == t[:, None]).any(1)
        if cap:
            g = group[safe]
            ok &= (g_taken == g[:, None]).sum(1) < cap
        w = lines[ok]
        if not len(w):
            if (n >= k).all():
                break
            continue
        out[w, n[w]], depth[w, n[w]] = row[w], j + 1
        if text is not None:
            t_taken[w, n[w]] = t[w]
        if cap:
            g_taken[w, n[w]] = g[w]
        n[w] += 1
    return out, depth


def take_mmr(pool: np.ndarray, score: np.ndarray, X: np.ndarray, lam: float, k: int = TAKE) -> tuple:
    """MMR over the first MMR_POOL of each list: next = argmax λ·score − (1 − λ)·(largest cosine to one taken)."""
    pool, score = pool[:, :MMR_POOL], score[:, :MMR_POOL]
    m, P = pool.shape
    out, depth = np.full((m, k), -1, np.int64), np.zeros((m, k), np.int64)
    for s in range(0, m, 256):
        pl, sc = pool[s:s + 256], score[s:s + 256]
        V = X[np.maximum(pl, 0)].astype(np.float64)
        V /= np.maximum(np.linalg.norm(V, axis=2, keepdims=True), 1e-30)
        near = np.zeros(pl.shape)
        free = pl >= 0
        lines = np.arange(len(pl))
        for j in range(min(k, P)):
            val = np.where(free, lam * np.where(free, sc, 0.0) - (1 - lam) * near, -np.inf)
            i = val.argmax(1)
            w = lines[free[lines, i]]
            out[s + w, j], depth[s + w, j] = pl[w, i[w]], i[w] + 1
            free[w, i[w]] = False
            c = np.einsum("mpd,md->mp", V, V[lines, i])
            near = c if j == 0 else np.maximum(near, c)
    return out, depth


def take(arm: str, pool: np.ndarray, score: np.ndarray, mem: Memory, X: np.ndarray) -> tuple:
    if arm == "plain":
        return take_capped(pool, None, mem.attempt, 0)
    if arm == "text":
        return take_capped(pool, mem.text_id, mem.attempt, 0)
    if arm in ("att2", "att1"):
        return take_capped(pool, mem.text_id, mem.attempt, int(arm[-1]))
    if arm == "task1":
        return take_capped(pool, mem.text_id, mem.task, 1)
    if arm.startswith("mmr"):
        return take_mmr(pool, score, X, int(arm[3:]) / 100)
    raise ValueError(arm)


# ---------------------------------------------------------------------------------- search over what is kept
def snap(S):
    """Scores rounded to 2⁻⁴⁰ (≈ 10⁻¹²), so that equal vectors tie exactly whatever order a processor adds in."""
    return (S * 2.0**40).round() / 2.0**40


def ranked_pools(X: np.ndarray, Q: np.ndarray, mem: Memory, q_repo: np.ndarray, fold: int | None, positions: dict,
                 fractions, device, depth: int, prefix: int = 4096, everything: bool = True) -> dict:
    """Exact search within each question's repository. positions: name → keep order (n,). Returns
    {(name, fraction): (rows (m, depth) int64, −1 = none; scores float64)}; ("everything", 1.0) with nothing forgotten."""
    import torch

    names = list(positions)
    inside = np.ones(mem.n, bool) if fold is None else mem.fold != fold
    size = int(inside.sum())
    m = len(Q)
    keys = ([("everything", 1.0)] if everything else []) + [(a, f) for a in names for f in fractions]
    out = {k: (np.full((m, depth), -1, np.int64), np.full((m, depth), -np.inf)) for k in keys}
    for r in np.unique(q_repo):
        rows = mem.rows_of_repo[r]
        rows = rows[inside[rows]]
        if not len(rows):
            continue
        qi = np.flatnonzero(q_repo == r)
        rows_t = torch.as_tensor(rows, device=device)
        Xr = torch.as_tensor(np.asarray(X[rows]), device=device).double()
        pos = torch.as_tensor(np.stack([positions[a][rows] for a in names]), device=device) if names else None
        for s in range(0, len(qi), 64):
            qq = qi[s:s + 64]
            S = snap(torch.as_tensor(Q[qq], device=device).double() @ Xr.T)
            v, i = torch.sort(S, dim=1, descending=True, stable=True)     # rows ascend, so ties go to the lower row
            if everything:
                L = min(depth, len(rows))
                top, val = out[keys[0]]
                top[qq, :L], val[qq, :L] = rows_t[i[:, :L]].cpu().numpy(), v[:, :L].cpu().numpy()
            if pos is None:
                continue
            L = min(prefix, len(rows))
            p = pos[:, i[:, :L]]                                           # (names, questions, L)
            for f in fractions:
                limit = int(np.floor(f * size + 1e-9))
                at = _first_kept(p, limit, depth)                          # places in the ranked list; L = none
                if L < len(rows):
                    a, b = torch.nonzero((at == L).any(2), as_tuple=True)
                    at = torch.where(at == L, len(rows), at)
                    for c in range(0, len(a), 256):                        # too few kept in the prefix: the whole list
                        aa, bb = a[c:c + 256], b[c:c + 256]
                        at[aa, bb] = _first_kept(pos[aa[:, None], i[bb]], limit, depth)
                none = at >= len(rows)
                safe = torch.where(none, 0, at)
                e = torch.arange(len(qq), device=device)[None, :, None]
                t = torch.where(none, -1, rows_t[i[e, safe]]).cpu().numpy()
                w = torch.where(none, -torch.inf, v[e, safe]).cpu().numpy()
                for j, name in enumerate(names):
                    top, val = out[(name, f)]
                    top[qq], val[qq] = t[j], w[j]
    return out


def _first_kept(p, limit: int, depth: int):
    """Places (…, depth) of the first kept memories (position < limit) along the last axis; its length where none."""
    import torch

    c = torch.cumsum(p < limit, dim=-1, dtype=torch.int32)
    want = torch.arange(1, depth + 1, device=p.device, dtype=torch.int32).expand(*c.shape[:-1], depth).contiguous()
    return torch.searchsorted(c.contiguous(), want)


# ---------------------------------------------------------------------------------- measures
MEASURES = ("hit1", "hit5", "hit10", "hit5_L2", "hit5_L3", "useful_attempts", "attempts", "depth5")


class Judge:
    """Relevance lookups for one set of questions."""

    def __init__(self, labels: dict, n: int):
        self.n = n
        self.keys = {L: np.sort(np.concatenate([q * n + np.asarray(r, np.int64) for q, r in enumerate(labels[L])]
                                               or [np.zeros(0, np.int64)])) for L in LABELS}
        self.has = {L: np.array([len(r) > 0 for r in labels[L]], bool) for L in LABELS}

    def relevant(self, qids: np.ndarray, top: np.ndarray, L: str) -> np.ndarray:
        k = self.keys[L]
        want = np.asarray(qids, np.int64)[:, None] * self.n + top
        if not len(k):
            return np.zeros(top.shape, bool)
        at = np.minimum(np.searchsorted(k, want), len(k) - 1)
        return (k[at] == want) & (top >= 0)

    def measure(self, qids: np.ndarray, top: np.ndarray, depth: np.ndarray, attempt: np.ndarray) -> np.ndarray:
        """(m, MEASURES) float32. depth5: the place in the ranked list of the fifth memory taken (0: fewer than five)."""
        rel = self.relevant(qids, top, "L1")
        out = np.zeros((len(top), len(MEASURES)), np.float32)
        for j, k in enumerate((1, 5, 10)):
            out[:, j] = rel[:, :k].any(1)
        out[:, 3] = self.relevant(qids, top[:, :5], "L2").any(1)
        out[:, 4] = self.relevant(qids, top[:, :5], "L3").any(1)
        a = np.where(top[:, :5] >= 0, attempt[np.maximum(top[:, :5], 0)], -1)
        out[:, 5] = distinct(np.where(rel[:, :5], a, -1))
        out[:, 6] = distinct(a)
        out[:, 7] = depth[:, :5].max(1) * (depth[:, 4] > 0)
        return out


def distinct(a: np.ndarray) -> np.ndarray:
    """Number of different values ≥ 0 in each row."""
    s = np.sort(a, axis=1)
    return ((s >= 0) & np.c_[np.ones(len(s), bool), s[:, 1:] != s[:, :-1]]).sum(1)


# ---------------------------------------------------------------------------------- intervals
def boot(diff: np.ndarray, repo: np.ndarray, n_boot: int = 2000, seed: int = 7) -> dict:
    """Mean of paired differences with 95 % intervals over questions and over repositories (whole ones drawn)."""
    d = np.asarray(diff, np.float64)
    rng = np.random.default_rng(seed)
    n = len(d)
    if n == 0:
        return {"diff": 0.0, "lo": 0.0, "hi": 0.0, "lo_repo": 0.0, "hi_repo": 0.0, "n": 0}
    q = np.array([d[rng.integers(0, n, n)].mean() for _ in range(n_boot)])
    codes = np.unique(repo, return_inverse=True)[1]
    total, count = np.bincount(codes, d), np.bincount(codes)
    pick = rng.integers(0, len(count), (n_boot, len(count)))
    c = total[pick].sum(1) / count[pick].sum(1)
    ql, qh = np.quantile(q, (0.025, 0.975))
    cl, ch = np.quantile(c, (0.025, 0.975))
    return {"diff": float(d.mean()), "lo": float(ql), "hi": float(qh), "lo_repo": float(cl), "hi_repo": float(ch), "n": int(n)}


def boot_share(policy: np.ndarray, rnd: np.ndarray, everything: np.ndarray, repo: np.ndarray, n_boot: int = 2000,
               seed: int = 8) -> dict:
    """Share of random forgetting's loss that a policy recovers, (P − R) / (A − R), with both intervals."""
    p, r, a = (np.asarray(x, np.float64) for x in (policy, rnd, everything))
    rng = np.random.default_rng(seed)
    n = len(p)
    share = lambda x, y: float(x / y) if abs(y) > 1e-12 else float("nan")        # noqa: E731
    qs = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        qs.append(share((p[i] - r[i]).mean(), (a[i] - r[i]).mean()))
    codes = np.unique(repo, return_inverse=True)[1]
    top, low = np.bincount(codes, p - r), np.bincount(codes, a - r)
    pick = rng.integers(0, len(top), (n_boot, len(top)))
    cs = [share(top[i].sum(), low[i].sum()) for i in pick]
    out = {"share": share((p - r).mean(), (a - r).mean())}
    for name, v in (("", qs), ("_repo", cs)):
        v = np.asarray(v)
        v = v[np.isfinite(v)]
        out["lo" + name], out["hi" + name] = (float(x) for x in np.quantile(v, (0.025, 0.975))) if len(v) else (float("nan"),) * 2
    return out
