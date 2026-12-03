import pytest

from submissions.validate_submission import validate


@pytest.fixture
def test_csv(tmp_path):
    p = tmp_path / "test.csv"
    p.write_text("id,text\n1,a\n2,b\n003,c\n")
    return p


def write(tmp_path, body):
    p = tmp_path / "sub.csv"
    p.write_text(body)
    return p


def test_good_file_passes(tmp_path, test_csv):
    sub = write(tmp_path, "id,sentiment\n2,neutral\n1,positive\n003,negative\n")
    assert validate(sub, test_csv) == []


@pytest.mark.parametrize(
    "body, msg",
    [
        ("id,label\n1,positive\n2,neutral\n003,negative\n", "columns"),
        ("id,sentiment,extra\n1,positive,x\n2,neutral,x\n003,negative,x\n", "columns"),
        ("id,sentiment\n1,positive\n1,neutral\n003,negative\n", "duplicate"),
        ("id,sentiment\n1,positive\n2,neutral\n", "missing"),
        ("id,sentiment\n1,positive\n2,neutral\n3,negative\n", "missing"),  # 003 != 3
        ("id,sentiment\n1,positive\n2,neutral\n003,negative\n4,neutral\n", "not in test"),
        ("id,sentiment\n1,Positive\n2,neutral\n003,negative\n", "invalid labels"),
        ("id,sentiment\n1,\n2,neutral\n003,negative\n", "invalid labels"),
    ],
)
def test_broken_files_rejected(tmp_path, test_csv, body, msg):
    errors = validate(write(tmp_path, body), test_csv)
    assert errors and any(msg in e for e in errors), errors
