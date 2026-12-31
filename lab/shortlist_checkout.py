"""Create separate staged PR and lab worktrees without modifying the original worktree."""

import os
import subprocess
import tempfile
from pathlib import Path

REV = "6d20b8939557bb0fba8fbeffd49f2e03d78d960b"
ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "work/lookatmyquant"
BRANCH = "inkling-stochastic-shortlist"
PATCH = ROOT / "open-source/inkling-dspark-shortlist.patch"
ADAPTER = ROOT / "open-source/inkling-expert-lora-v2.patch"


def git(folder, *cmd, index=None):
    env = dict(os.environ)
    if index is not None:
        env["GIT_INDEX_FILE"] = str(index)
    return subprocess.check_output(["git", "-C", str(folder), *map(str, cmd)], text=True, env=env).strip()


def prepare(base, path, patches, branch=None, rev=REV):
    if git(base, "rev-parse", "HEAD") != rev:
        raise ValueError("unexpected baseline")
    fresh = not path.exists()
    if fresh:
        args = ["-b", branch] if branch else ["--detach"]
        git(base, "worktree", "add", *args, path, rev)
    if (
        Path(git(path, "rev-parse", "--show-toplevel")).resolve() != path.resolve()
        or git(path, "rev-parse", "HEAD") != rev
    ):
        raise ValueError("unexpected worktree " + str(path))
    if branch and git(path, "branch", "--show-current") != branch:
        raise ValueError("different branch")
    if git(path, "diff", "--name-only") or git(path, "ls-files", "--others", "--exclude-standard"):
        raise ValueError("preserve local changes in " + str(path))
    # Compare the complete index to applying only the requested changes to the pinned commit.
    with tempfile.TemporaryDirectory() as d:
        index = Path(d) / "index"
        git(path, "read-tree", rev, index=index)
        steps = [git(path, "write-tree", index=index)]
        for p in patches:
            git(path, "apply", "--cached", p, index=index)
            steps.append(git(path, "write-tree", index=index))
        actual = git(path, "write-tree")
        if actual not in steps:
            raise ValueError("unexpected staged edits in " + str(path))
        for p in patches[steps.index(actual) :]:
            git(path, "apply", "--index", p)
        if git(path, "write-tree") != steps[-1]:
            raise ValueError("incorrect staged changes")
    git(path, "diff", "--cached", "--check")
    print(path, git(path, "diff", "--cached", "--stat"), sep="\n")


if __name__ == "__main__":
    prepare(BASE, ROOT / "work/adapter-pr", [ADAPTER], "inkling-shared-expert-lora")
    prepare(BASE, ROOT / "work/dspark-pr", [PATCH], BRANCH)
    prepare(BASE, ROOT / "work/dspark-runtime", [PATCH, ADAPTER])
