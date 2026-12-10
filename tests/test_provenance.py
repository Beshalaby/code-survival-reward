import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from provenance import FileState, apply_agent_edit, turn_survival


def test_basic_keep_and_delete():
    s = FileState(["a", "b"])
    s = apply_agent_edit(s, "a\nx1\nx2\nb", turn_id=1)
    assert s.tags == ["base", "agent", "agent", "base"]
    assert turn_survival(s, "a\nx1\nb", 1) == (1, 2)


def test_self_overwrite_and_two_turns():
    s = FileState(["a"])
    s = apply_agent_edit(s, "a\nx1", 1)
    s = apply_agent_edit(s, "a\ny1\ny2", 2)  # turn 2 overwrites turn 1's line
    assert turn_survival(s, "a\ny1\ny2", 1) == (0, 0)  # nothing of turn 1 left in final state
    assert turn_survival(s, "a\ny1\ny2", 2) == (2, 2)


def test_whitespace_normalization():
    s = apply_agent_edit(FileState([]), "def f(x):\n    return x+1", 1)
    committed = "def f(x):  \n        return   x+1"
    assert turn_survival(s, committed, 1, normalize=True) == (2, 2)
    assert turn_survival(s, committed, 1, normalize=False) == (0, 2)


def test_human_modification_breaks_survival():
    s = apply_agent_edit(FileState([]), "x = 1\ny = 2\nz = 3", 1)
    assert turn_survival(s, "x = 1\ny = 20\nz = 3", 1) == (2, 3)
