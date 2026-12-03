import pytest

from scraper.parse import decode_pieces, encode_pieces, extract_review_id, fnv1a32


def test_fnv1a32_known_values():
    assert fnv1a32("") == 0x811C9DC5
    assert fnv1a32("a") == 0xE40C292C


@pytest.mark.parametrize("flow", ["flow-1", "eyJhbGciOi.abc", "ü-ñ-🙂"])
def test_decode_roundtrip_drops_decoys(flow):
    real = ["Le ", "couscous ", "était ", "mli7 ", "bzaf", " ✨"]
    pieces, span = encode_pieces(flow, real, ["DECOY ", "fake "])
    assert decode_pieces(flow, pieces, span) == "".join(real)


def test_wrong_flow_token_fails_or_differs():
    real = ["a ", "b ", "c"]
    pieces, span = encode_pieces("right", real, ["x"])
    assert decode_pieces("wrong", pieces, span) != "a b c"


def test_extract_id_prefers_explicit_field():
    assert extract_review_id({"signalCode": "S1"}, {"reviewId": 42}) == ("42", "reveal.reviewId")
    assert extract_review_id({"signalCode": "S1"}, {}) == ("S1", "card.signalCode")
    with pytest.raises(ValueError):
        extract_review_id({}, {})


def test_pieces_without_separators_are_space_joined():
    pieces, span = encode_pieces("f", ["Les", "meilleurs 🙏🏻"], ["Pizza wasn’t great."])
    assert decode_pieces("f", pieces, span) == "Les meilleurs 🙏🏻"
