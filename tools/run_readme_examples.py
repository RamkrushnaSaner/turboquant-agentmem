"""Run the Python examples of README.md, in order, in an empty folder, with the installed packages.

    python -I tools/run_readme_examples.py        # -I: the repository itself is not on the import path
"""
import os
import re
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> None:
    with open(os.path.join(ROOT, "README.md"), encoding="utf-8") as f:
        blocks = re.findall(r"```python\n(.*?)```", f.read(), re.S)
    if len(blocks) != 2:
        raise SystemExit(f"README.md: expected 2 Python examples, found {len(blocks)}")
    names: dict = {}
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)
        for block in blocks:
            exec(compile(block, "README.md", "exec"), names)            # the repository's own documentation
        index, store, hits, ids = names["index"], names["store"], names["hits"], names["ids"]
        assert index.nbytes() / 10_000 == 100, index.nbytes()
        assert names["scores"].shape == (2, 5) and hits.ids.shape == (2, 5)
        assert hits.ids[:, 0].tolist() == ids[:2].tolist(), "a stored vector must be its own nearest neighbour"
        again = store.search(names["X"][:2].numpy(), k=5)
        assert not set(again.ids.ravel().tolist()) & set(ids[:10].tolist()), "a deleted memory was returned"
        store.close()
        os.chdir(ROOT)
    import agentmem
    import turboquant
    from turboquant import cpu_search

    print("README examples pass |", os.path.dirname(turboquant.__file__), "|", os.path.dirname(agentmem.__file__))
    print("C kernel:", cpu_search.info() if cpu_search.available() else f"not available ({cpu_search.build_error()})")


if __name__ == "__main__":
    main()
