"""Saving progress so that nothing finished is ever lost or computed twice (Stage 8b).

* Answers: one JSON line each, appended and closed at once (`append_jsonl`). A line cut off by a disconnect is
  skipped when read, and the file is first given its missing line end, so the next line is not glued to it
  (`repair_jsonl`). Reading keeps the first row of each key (`read_jsonl`), so a duplicate can never count twice.
* Steps and settings: a small JSON file replaced in one move (`write_json_atomic`), never half-written.
* One run at a time per machine (`RunLock`): a second run started while the first still holds the GPU stops at once
  instead of writing the same answers twice.
"""
from __future__ import annotations

import json
import os
import tempfile


def repair_jsonl(path: str) -> bool:
    """If the file's last line has no line end (cut off), add one. Returns True if it repaired something."""
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return False
    with open(path, "rb") as f:
        f.seek(-1, os.SEEK_END)
        last = f.read(1)
    if last == b"\n":
        return False
    with open(path, "a", encoding="utf-8") as f:
        f.write("\n")
    return True


def read_jsonl(path: str, key=None, keep=None) -> tuple[list, int]:
    """Rows of a JSONL file: unreadable lines skipped, rows failing `keep(row)` left out, and only the first row of
    each `key(row)`. Returns (rows, number of unreadable lines)."""
    rows, bad, seen = [], 0, set()
    if not os.path.exists(path):
        return rows, bad
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                bad += 1
                continue
            if not isinstance(r, dict) or (keep is not None and not keep(r)):
                continue
            if key is not None:
                try:
                    k = key(r)
                except (KeyError, TypeError):
                    bad += 1
                    continue
                if k in seen:
                    continue
                seen.add(k)
            rows.append(r)
    return rows, bad


def append_jsonl(path: str, row: dict) -> None:
    """Append one row as one line and close the file (so it is on disk / Drive before the next answer starts)."""
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()


def write_json_atomic(path: str, obj, **kw) -> None:
    """Write JSON to a temporary file next to `path`, then move it into place: readers see the old or the new file,
    never a half-written one."""
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d, prefix=".tmp_", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, **kw)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def read_json(path: str, default=None):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return default


class RunLock:
    """An exclusive lock on a local file (not on Drive). Held for the whole run; released when the process ends,
    even if it is killed, because the operating system drops the lock with the process."""

    def __init__(self, name: str = "tq_stage8b"):
        self.path = os.path.join(tempfile.gettempdir(), f"{name}.lock")
        self._f = None

    def __enter__(self):
        import fcntl

        self._f = open(self.path, "w")
        try:
            fcntl.flock(self._f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self._f.close()
            self._f = None
            raise RuntimeError("Another Stage 8b run is still active on this machine (an earlier cell may still be "
                               "running in the background). Wait for it, or Runtime → Restart session, then run "
                               "the notebook again — saved answers are kept.") from None
        self._f.write(str(os.getpid()))
        self._f.flush()
        return self

    def __exit__(self, *exc):
        import fcntl

        if self._f is not None:
            fcntl.flock(self._f, fcntl.LOCK_UN)
            self._f.close()
            self._f = None
        return False


def code_fingerprint(root: str = ".") -> str:
    """SHA-256 over every file of turboquant/, experiments/ and tests/ (names and bytes; caches ignored): the
    notebook repeats the test suite only when this, or a library version, has changed."""
    import hashlib

    h = hashlib.sha256()
    for sub in ("turboquant", "experiments", "tests"):
        base = os.path.join(root, sub)
        for dirpath, dirs, files in os.walk(base):
            dirs[:] = sorted(d for d in dirs if d != "__pycache__" and not d.startswith("."))
            for f in sorted(files):
                if f.endswith((".pyc", ".pyo")) or f.startswith("."):
                    continue
                path = os.path.join(dirpath, f)
                h.update(os.path.relpath(path, root).replace(os.sep, "/").encode() + b"\0")
                with open(path, "rb") as fh:
                    h.update(fh.read())
    return h.hexdigest()
