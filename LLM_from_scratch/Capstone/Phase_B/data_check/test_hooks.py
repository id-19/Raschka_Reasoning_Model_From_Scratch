"""Tests for dedup_files.py and hooks.py. Run from Phase_B: uv run --no-sync python -m data_check.test_hooks"""
import tempfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from data_check import dedup_files, hooks
from data_check.clean import clean_story
from data_loader import is_val
from learning_dynamics.split import is_reserved

GOOD = "Once upon a time there was a little girl named Lily. She loved to play outside with her dog every day, and they were very happy together all the time. One day it rained."


def dedup_keeps_the_first_copy_and_the_text():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "in").mkdir()
        a, b, c = GOOD, GOOD + " Mia came.", "  " + GOOD  # c differs only in whitespace: not an exact duplicate
        # two row groups in file 0, a repeat from file 0 inside file 1
        with pq.ParquetWriter(tmp / "in" / "train-0.parquet", pa.schema([("text", pa.string())])) as w:
            w.write_table(pa.table({"text": [a, b, a]}))
            w.write_table(pa.table({"text": [b, c]}))
        pq.write_table(pa.table({"text": [a, "new story", c]}), tmp / "in" / "train-1.parquet")
        seen = set()
        counts = [dedup_files.dedup_file(tmp / "in" / f"train-{i}.parquet", tmp / f"train-{i}.parquet", seen) for i in (0, 1)]
        assert counts == [(5, 3), (3, 1)], counts
        assert pq.read_table(tmp / "train-0.parquet").column("text").to_pylist() == [a, b, c]
        assert pq.read_table(tmp / "train-1.parquet").column("text").to_pylist() == ["new story"]
        assert pq.read_table(tmp / "train-0.parquet").schema.names == ["text"]


def dedup_keeps_the_validation_split():
    texts = [f"story number {i} " + GOOD for i in range(300)] * 2
    with tempfile.TemporaryDirectory() as tmp:
        pq.write_table(pa.table({"text": texts}), Path(tmp) / "train-0.parquet")
        dedup_files.dedup_file(Path(tmp) / "train-0.parquet", Path(tmp) / "out.parquet", set())
        kept = pq.read_table(Path(tmp) / "out.parquet").column("text").to_pylist()
    assert kept == texts[:300]
    assert [is_val(t, 100) for t in kept] == [is_val(t, 100) for t in texts[:300]]


def drop_bad_has_the_right_polarity():
    assert hooks.drop_bad("too short") is True  # rejected by keep_story: left out
    assert hooks.drop_bad(GOOD) is False


def reserved_rule_reads_the_raw_text():
    raw = [f"story {i}: Mom said donâ€™t go.  " + GOOD for i in range(400)]
    assert hooks.drop_bad_or_reserved.on_raw
    for r in raw:
        assert hooks.drop_bad_or_reserved(r) == (is_reserved(r) or hooks.drop_bad(hooks.clean(r)))
    reserved = [r for r in raw if is_reserved(r)]
    assert 20 < len(reserved) < 140 and all(hooks.drop_bad_or_reserved(r) for r in reserved)
    # the same stories after cleaning would give a different answer: that is why the raw text is used
    assert any(is_reserved(r) != is_reserved(clean_story(r)) for r in raw)


def clean_hook_is_clean_story():
    assert hooks.clean("a  b\n\n\n\nc") == clean_story("a  b\n\n\n\nc") and hooks.clean.__name__ == "clean"


CHECKS = [dedup_keeps_the_first_copy_and_the_text, dedup_keeps_the_validation_split, drop_bad_has_the_right_polarity, reserved_rule_reads_the_raw_text, clean_hook_is_clean_story]

if __name__ == "__main__":
    passed = 0
    for check in CHECKS:
        try:
            check()
        except Exception as e:
            print(f"FAIL  {check.__name__}: {type(e).__name__} {e}")
        else:
            passed += 1
            print(f"ok    {check.__name__}")
    print(f"{passed}/{len(CHECKS)} passed")
