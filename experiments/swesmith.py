"""SWE-smith data for TurboQuant-AgentMem (Phase 1): pinned downloads, reading, and parsing.

Two datasets, both MIT-licensed, both pinned to one commit so every run reads the same bytes:
* SWE-bench/SWE-smith-trajectories @ 08e109b4 — coding-agent attempts (SWE-agent + Claude 3.7 Sonnet). Columns:
  messages (a JSON list of chat messages), instance_id, resolved, model, traj_id, patch (the agent's diff; can be
  empty even when resolved). Files: data/{ticks,tool,train,xml}-0000k-of-00008.parquet.
* SWE-bench/SWE-smith @ ea6d7173 — the task instances. Columns: instance_id, patch (the diff that INTRODUCES the
  bug: the files it touches are the files a fix must touch), FAIL_TO_PASS, PASS_TO_PASS, image_name, repo,
  problem_statement. Files: data/train-000kk-of-00011.parquet.

Parsing is defensive: a message list that cannot be read is counted, never guessed.
"""
from __future__ import annotations

import hashlib
import json
import os
import re

TRAJ_REPO = "SWE-bench/SWE-smith-trajectories"
TRAJ_REV = "08e109b4a59eaeebf80e4675cd125d42e7ac99a4"
TASK_REPO = "SWE-bench/SWE-smith"
TASK_REV = "ea6d7173829c7ec8fa16c22055699ff2e9188091"
TRAJ_SPLITS = ("tool", "xml", "ticks", "train")
TRAJ_FILES = {s: tuple(f"data/{s}-{i:05d}-of-00008.parquet" for i in range(8)) for s in TRAJ_SPLITS}
TASK_FILES = tuple(f"data/train-{i:05d}-of-00011.parquet" for i in range(11))
TRAJ_COLUMNS = ("instance_id", "traj_id", "resolved", "model", "patch", "messages")
TASK_COLUMNS = ("instance_id", "repo", "patch", "problem_statement")

_IID = re.compile(r"^(?P<repo>.+?)\.(?P<commit>[0-9a-f]{8})\.(?P<variant>.+)$")
_DIFF = re.compile(r"^diff --git a/(\S+) b/(\S+)", re.M)
_PLUS = re.compile(r"^\+\+\+ (?:b/)?(\S+)", re.M)
_MINUS = re.compile(r"^--- (?:a/)?(\S+)", re.M)
_PR = re.compile(r"<pr_description>\s*(.*?)\s*</pr_description>", re.S)


class ParseError(ValueError):
    pass


# ---------------------------------------------------------------------------------- identifiers and patches
def parse_instance_id(iid: str) -> dict:
    """'owner__name.<8-hex commit>.<variant>' → repo, commit, variant, bug_type (variant without its random tail)."""
    m = _IID.match(iid or "")
    if not m:
        return {"repo": None, "commit": None, "variant": None, "bug_type": None}
    v = m["variant"]
    return {"repo": m["repo"], "commit": m["commit"], "variant": v,
            "bug_type": v.rsplit("__", 1)[0] if "__" in v else v}


def repo_of_task(repo_field: str) -> str | None:
    """The tasks' `repo` column: 'swesmith/owner__name.<commit>' → 'owner__name'."""
    if not repo_field:
        return None
    name = repo_field.split("/", 1)[-1]
    m = re.match(r"^(.+?)\.[0-9a-f]{8}$", name)
    return m.group(1) if m else name


def patch_files(patch: str | None) -> list:
    """Files a unified diff touches (new path; old path for deletions), sorted and unique."""
    if not patch:
        return []
    out = set()
    for a, b in _DIFF.findall(patch):
        out.add(a if b == "/dev/null" else b)
    if not out:                                            # a diff without 'diff --git' headers
        plus = [p for p in _PLUS.findall(patch) if p != "/dev/null"]
        minus = [p for p in _MINUS.findall(patch) if p != "/dev/null"]
        out.update(plus or minus)
    return sorted(out)


# ---------------------------------------------------------------------------------- messages
def content_text(content) -> str:
    """A message's text: a string, or a list of {type, text} parts (other part types ignored)."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type", "text") == "text")
    if isinstance(content, dict):
        return content.get("text", "")
    raise ParseError(f"unexpected content type {type(content).__name__}")


def task_text(first_user: str) -> str:
    """The bug report inside the first user message (<pr_description> … </pr_description>), else the whole text."""
    m = _PR.search(first_user or "")
    return m.group(1).strip() if m else (first_user or "").strip()


def _action_of(m: dict) -> tuple[str, str]:
    """(thought, action) of an assistant message, for both formats: structured tool calls, or plain text."""
    thought = m.get("thought") or ""
    action = m.get("action") or ""
    if not action and m.get("tool_calls"):
        parts = []
        for c in m["tool_calls"]:
            f = (c or {}).get("function") or {}
            parts.append(f"{f.get('name', '')} {f.get('arguments', '')}".strip())
        action = "\n".join(parts)
    text = content_text(m.get("content"))
    if not action:                                          # text formats: the whole reply is thought + action
        action = text
    elif not thought and text and text != action:
        thought = text
    return thought, action


def parse_steps(messages) -> dict:
    """Split one trajectory into steps. A step = one assistant message (thought + action) and the observation that
    follows it (all user / tool messages up to the next assistant message). Messages marked is_demo (SWE-agent's
    demonstration) are skipped and counted. Returns {"task", "steps", "format", "n_messages", "demo_messages"}.
    Raises ParseError if the list cannot be read or holds no task."""
    if isinstance(messages, str):
        try:
            messages = json.loads(messages)
        except json.JSONDecodeError as e:
            raise ParseError(f"messages are not valid JSON: {e}") from None
    if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
        raise ParseError("messages are not a list of objects")
    task, steps, cur, fmt, demo = None, [], None, "text", 0
    for m in messages:
        role = m.get("role")
        if m.get("is_demo"):                                # SWE-agent demonstration turns are not this agent's work
            demo += 1
            continue
        if role == "system":
            continue
        if role == "assistant":
            if m.get("tool_calls"):
                fmt = "tool_calls"
            thought, action = _action_of(m)
            cur = {"thought": thought, "action": action, "observation": ""}
            steps.append(cur)
        elif role in ("user", "tool"):
            text = content_text(m.get("content"))
            if task is None and role == "user" and cur is None:
                task = text
            elif cur is not None:
                cur["observation"] = (cur["observation"] + "\n" + text) if cur["observation"] else text
        else:
            raise ParseError(f"unknown role {role!r}")
    if task is None:
        raise ParseError("no task message")
    return {"task": task, "steps": steps, "format": fmt, "n_messages": len(messages), "demo_messages": demo}


# ---------------------------------------------------------------------------------- files an action touches
EDIT_CMDS = ("str_replace", "create", "insert", "undo_edit")
_LINE = re.compile(r"str_replace_editor\s+(?P<cmd>str_replace|create|insert|undo_edit|view)\s+(?P<path>/testbed/[^\s'\"`<>]+)")
_XML = re.compile(r"<function=str_replace_editor>(?P<body>.*?)(?:</function>|$)", re.S)
_XCMD = re.compile(r"<parameter=command>\s*(\w+)\s*</parameter>")
_XPATH = re.compile(r"<parameter=path>\s*(/testbed/[^<\s]+)\s*</parameter>")
_JCMD = re.compile(r'"command"\s*:\s*"(\w+)"')
_JPATH = re.compile(r'"path"\s*:\s*"(/testbed/[^"]+)"')


def _rel(p: str) -> str:
    return p[len("/testbed/"):].rstrip(".,;:)]}'\"") if p.startswith("/testbed/") else p


def action_files(action: str) -> dict:
    """Files an action opens with the editor tool: {"edited": set, "viewed": set} (paths relative to the repository).
    Understands the command-line form ('str_replace_editor str_replace /testbed/x.py …'), the XML form
    (<function=str_replace_editor><parameter=command>…<parameter=path>…) and JSON tool arguments. Edits made through
    the shell (sed -i, cat >) are not seen."""
    out = {"edited": set(), "viewed": set()}
    if not action or "str_replace_editor" not in action:
        return out

    def add(cmd, path):
        if cmd in EDIT_CMDS:
            out["edited"].add(_rel(path))
        elif cmd == "view":
            out["viewed"].add(_rel(path))

    for m in _LINE.finditer(action):
        add(m["cmd"], m["path"])
    for b in _XML.finditer(action):
        c, p = _XCMD.search(b["body"]), _XPATH.search(b["body"])
        if c and p:
            add(c.group(1), p.group(1))
    if not out["edited"] and not out["viewed"]:
        c, p = _JCMD.search(action), _JPATH.search(action)
        if c and p:
            add(c.group(1), p.group(1))
    return out


# ---------------------------------------------------------------------------------- files
def iter_rows(path: str, columns, batch_size: int = 256):
    """Rows of a Parquet file as dicts, a batch at a time (bounded memory)."""
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=batch_size, columns=list(columns)):
        yield from batch.to_pylist()


def num_rows(path: str) -> int:
    import pyarrow.parquet as pq

    return pq.ParquetFile(path).metadata.num_rows


def sha256_file(path: str, block: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(block)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def download(repo: str, files, revision: str, cache_dir: str, log=print) -> dict:
    """Pinned files of a Hugging Face dataset → {relative name: local path}. Already-downloaded files are reused."""
    from huggingface_hub import hf_hub_download

    out = {}
    for i, f in enumerate(files, 1):
        out[f] = hf_hub_download(repo, f, repo_type="dataset", revision=revision, cache_dir=cache_dir)
        log(f"  {repo} {f} ({i}/{len(files)}) {os.path.getsize(out[f]) / 1e6:,.0f} MB")
    return out
