"""Response -> Review records. Mirrors the archive frontend's reveal decoding."""

from __future__ import annotations

import re

from scraper.models import Review

H = 65521  # prime modulus used by the frontend
J = 30011  # span offset


def fnv1a32(s: str) -> int:
    h = 2166136261
    for b in s.encode("utf-8"):
        h = ((h ^ b) * 16777619) & 0xFFFFFFFF
    return h


def _keys(flow_token: str) -> tuple[int, int]:
    i = fnv1a32(flow_token)
    return i % (H - 1) + 1, (i >> 16) % H  # r, l


def decode_pieces(flow_token: str, pieces: list[dict], span: int) -> str | None:
    """Return the real text, or None where the frontend would say 'could not be displayed'."""
    r, off = _keys(flow_token)
    d = pow(r, H - 2, H)

    def unmask(m: int) -> int:
        return (m - off) % H * d % H

    u = unmask(int(span)) - J
    if u < 0 or u > len(pieces):
        return None
    real = [(unmask(int(p["o"])), p["t"]) for p in pieces]
    text = " ".join(t for pos, t in sorted(x for x in real if x[0] < u))
    return " ".join(text.split())  # real pieces carry no separators; normalize whitespace


def encode_pieces(flow_token: str, real: list[str], decoys: list[str]) -> tuple[list[dict], int]:
    """Inverse of decode_pieces. Used only by tests to build fixtures."""
    r, off = _keys(flow_token)
    n = len(real)
    items = [(i, t) for i, t in enumerate(real)] + [(n + 5 + i, t) for i, t in enumerate(decoys)]
    pieces = [{"t": t, "o": (pos * r + off) % H} for pos, t in reversed(items)]
    return pieces, ((n + J) * r + off) % H


_ID_KEYS = ("reviewId", "review_id", "id", "originalId", "sourceId")


def extract_review_id(card: dict, reveal: dict) -> tuple[str, str]:
    """(id, source). Field is unconfirmed until recon on real responses (see recon/notes.md)."""
    for src_name, src in (("reveal", reveal), ("card", card)):
        for k in _ID_KEYS:
            if src.get(k) not in (None, ""):
                return str(src[k]), f"{src_name}.{k}"
    for k in ("reviewLabel", "signalCode"):
        for src_name, src in (("reveal", reveal), ("card", card)):
            v = src.get(k)
            if v:
                m = re.search(r"\d[\w-]*", str(v)) if k == "reviewLabel" else None
                return (m.group(0) if m else str(v)), f"{src_name}.{k}"
    raise ValueError("no review id found in card or reveal response")


def review_from_reveal(card: dict, reveal: dict) -> Review:
    text = decode_pieces(reveal["flowToken"], reveal.get("pieces", []), reveal.get("span", -1))
    if text is None:
        raise ValueError(f"reveal for {card.get('reviewToken')} could not be decoded")
    rid, id_source = extract_review_id(card, reveal)
    return Review(
        review_id=rid,
        text=text.strip(),
        sentiment=reveal.get("sentimentLabel") or card.get("sentimentLabel"),
        extra={
            "id_source": id_source,
            "review_token": card.get("reviewToken"),
            "signal_code": card.get("signalCode"),
            "review_label": reveal.get("reviewLabel") or card.get("reviewLabel"),
            "card_sentiment": card.get("sentimentLabel"),
            "tags": reveal.get("tags"),
            "details": card.get("details"),
        },
    )
