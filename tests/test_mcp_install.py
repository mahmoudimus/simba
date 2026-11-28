import subprocess

import pytest

from simba import mcp_install
from simba.mcp_install import register

pytestmark = pytest.mark.real_mcp_register


class Fake:
    def __init__(self, get_out=None, missing=False, add_rc=0):
        self.calls = []
        self.get_out = get_out
        self.missing = missing
        self.add_rc = add_rc

    def __call__(self, argv, **kw):
        assert isinstance(argv, list) and not kw.get("shell")
        if self.missing:
            raise FileNotFoundError(argv[0])
        self.calls.append(argv)
        if argv[2] == "get":
            if self.get_out is None:
                return subprocess.CompletedProcess(argv, 1, "", "not found")
            return subprocess.CompletedProcess(argv, 0, self.get_out, "")
        rc = self.add_rc if argv[2] == "add" else 0
        return subprocess.CompletedProcess(argv, rc, "", "")


@pytest.fixture(autouse=True)
def _simba(monkeypatch):
    monkeypatch.setattr(mcp_install.shutil, "which", lambda n: "/bin/simba")


OURS = "simba-rlm:\n  Command: /bin/simba\n  Args: neuron run --root-dir . --rlm-only\n"
OURS_CODEX = (
    "simba-rlm\n  command: /bin/simba\n  args: neuron, run, --root-dir, ., --rlm-only\n"
)
THEIRS = "simba-rlm:\n  Command: node\n  Args: server.js\n"


def test_claude_add():
    f = Fake()
    assert register("claude", runner=f) == "added"
    assert f.calls[-1] == [
        "claude",
        "mcp",
        "add",
        "--scope",
        "user",
        "simba-rlm",
        "--",
        "/bin/simba",
        "neuron",
        "run",
        "--root-dir",
        ".",
        "--rlm-only",
    ]


def test_codex_add():
    f = Fake()
    assert register("codex", runner=f) == "added"
    assert f.calls[-1][:5] == ["codex", "mcp", "add", "simba-rlm", "--"]


@pytest.mark.parametrize("rt,out", [("claude", OURS), ("codex", OURS_CODEX)])
def test_unchanged(rt, out):
    f = Fake(get_out=out)
    assert register(rt, runner=f) == "unchanged"
    assert all(c[2] == "get" for c in f.calls)


def test_preserves_user_entry():
    f = Fake(get_out=THEIRS)
    assert register("claude", runner=f) == "preserved"
    assert all(c[2] == "get" for c in f.calls)


def test_remove_only_ours():
    f = Fake(get_out=THEIRS)
    assert register("claude", remove=True, runner=f) == "preserved"
    assert all(c[2] == "get" for c in f.calls)
    f = Fake(get_out=OURS)
    assert register("claude", remove=True, runner=f) == "removed"
    assert f.calls[-1] == ["claude", "mcp", "remove", "--scope", "user", "simba-rlm"]
    f = Fake(get_out=OURS_CODEX)
    assert register("codex", remove=True, runner=f) == "removed"
    assert f.calls[-1] == ["codex", "mcp", "remove", "simba-rlm"]
    assert register("codex", remove=True, runner=Fake()) == "absent"


def test_missing_cli():
    assert register("claude", runner=Fake(missing=True)) == "skipped: claude not found"
    assert register("codex", remove=True, runner=Fake(missing=True)) == (
        "skipped: codex not found"
    )


def test_add_failure_and_unknown():
    assert register("claude", runner=Fake(add_rc=2)).startswith("failed")
    assert register("vim", runner=Fake()).startswith("skipped")
