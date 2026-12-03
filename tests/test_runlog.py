import json

import pytest

from runlog import file_sha256, start_run


def test_run_json_written(tmp_path):
    data = tmp_path / "d.txt"
    data.write_text("hello")
    with start_run("smoke", runs_dir=tmp_path / "runs", seed=0) as run:
        run.add_data("harvest", data)
        run.log(cv_macro_f1=0.5)
    rec = json.loads(run.path.read_text())
    assert rec["status"] == "ok"
    assert rec["params"] == {"seed": 0}
    assert rec["data"]["harvest"]["sha256"] == file_sha256(data)
    assert rec["results"]["cv_macro_f1"] == 0.5
    assert rec["start"] and rec["end"]
    assert "commit" in rec["git"]


def test_failed_run_still_written(tmp_path):
    with pytest.raises(RuntimeError):
        with start_run("boom", runs_dir=tmp_path) as run:
            raise RuntimeError("x")
    rec = json.loads(run.path.read_text())
    assert rec["status"] == "failed"
    assert "RuntimeError" in rec["error"]
