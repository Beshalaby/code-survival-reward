import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from phase5_metric import f1

def test_identical():
    assert f1({"a": "x\n"}, {"a": "x\ny\nz\n"}, {"a": "x\ny\nz\n"}) == 1.0

def test_unchanged_candidate():
    assert f1({"a": "x\n"}, {}, {"a": "x\ny\n"}) == 0.0

def test_partial_and_whitespace():
    # candidate adds y (indented differently) and w; reference adds y and z -> tp 1, 2*1/(2+2)
    assert f1({"a": "x\n"}, {"a": "x\n  y\nw\n"}, {"a": "x\ny\nz\n"}) == 0.5

def test_both_empty():
    assert f1({"a": "x\n"}, {}, {"a": "x\n"}) == 1.0

from phase5_metric import fuzzy_f1

def test_fuzzy_identical_and_empty():
    assert fuzzy_f1({"a": "x\n"}, {"a": "x\ny\n"}, {"a": "x\ny\n"}) == 1.0
    assert fuzzy_f1({"a": "x\n"}, {}, {"a": "x\ny\n"}) == 0.0
    assert fuzzy_f1({"a": "x\n"}, {}, {"a": "x\n"}) == 1.0

def test_fuzzy_partial_credit():
    pre = {"a": "x\n"}
    ref = {"a": "x\nreturn total + 1\n"}
    near = fuzzy_f1(pre, {"a": "x\nreturn total + 2\n"}, ref)
    far = fuzzy_f1(pre, {"a": "x\nprint('hello world')\n"}, ref)
    assert 0.9 < near < 1.0 and far < near
    assert f1(pre, {"a": "x\nreturn total + 2\n"}, ref) == 0.0
