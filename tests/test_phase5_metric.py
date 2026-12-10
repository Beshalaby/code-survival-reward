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
