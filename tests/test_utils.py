"""
Docstring
"""

from src import utils


def test_load_jsonl():
    pth = "./tests/samples/arguments_meta.jsonl"
    records = utils.load_jsonl(pth)
    recs = records[0]
    assert len(recs) == 1
