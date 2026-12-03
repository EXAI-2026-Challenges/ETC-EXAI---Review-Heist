"""Label set and text helpers shared by the modeling code."""

from __future__ import annotations

import re
import unicodedata

CLASSES = ["negative", "neutral", "positive"]

_AR_DIACRITICS = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭـ]")  # + tatweel
_NON_WORD = re.compile(r"[^\w]+", re.UNICODE)
_REPEATS = re.compile(r"(.)\1{2,}")


def dedup_key(text: str) -> str:
    """Aggressive normalization used ONLY to group near-duplicates for CV.
    Not used as model input. Keeps digits (Arabizi 3/7/9) and both scripts."""
    t = unicodedata.normalize("NFKC", str(text)).casefold()
    t = _AR_DIACRITICS.sub("", t)
    t = _NON_WORD.sub(" ", t).replace("_", " ")
    t = _REPEATS.sub(r"\1\1", t)  # "bzzzzaf" -> "bzzaf"
    return " ".join(t.split())


# Archive label strings -> CLASSES. Extend after recon shows the real sentimentLabel values.
LABEL_MAP = {
    "negative": "negative", "neg": "negative", "négatif": "negative", "negatif": "negative",
    "neutral": "neutral", "neu": "neutral", "neutre": "neutral", "mixed": "neutral",
    "positive": "positive", "pos": "positive", "positif": "positive",
}


def map_labels(raw) -> list[str]:
    import pandas as pd

    s = pd.Series(raw).astype(str).str.strip().str.casefold()
    mapped = s.map(LABEL_MAP)
    unknown = sorted(s[mapped.isna()].unique())
    if unknown:
        raise ValueError(f"unmapped sentiment labels {unknown[:10]}; add them to LABEL_MAP")
    return mapped.tolist()


def load_harvest(path: str):
    """Harvest parquet/csv (from scraper.export) or the sqlite db -> id, text, label."""
    import sqlite3
    from pathlib import Path

    import pandas as pd

    p = Path(path)
    if p.suffix == ".db":
        with sqlite3.connect(p) as conn:
            df = pd.read_sql_query("SELECT review_id, text, sentiment FROM reviews", conn)
    elif p.suffix == ".parquet":
        df = pd.read_parquet(p)
    else:
        df = pd.read_csv(p, dtype=str, keep_default_na=False)
    df = df.rename(columns={"review_id": "id"})
    df["id"] = df["id"].astype(str)
    df["label"] = map_labels(df["sentiment"])
    return df[["id", "text", "label"]].reset_index(drop=True)


def load_test(path: str, text_col: str = "review"):
    import pandas as pd

    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    return df.rename(columns={text_col: "text"})[["id", "text"]]


_ARABIC = re.compile(r"[؀-ۿ]")
_LATIN = re.compile(r"[A-Za-z]")
_ARABIZI = re.compile(r"\b(?=\w*[A-Za-z])(?=\w*[2379])[A-Za-z0-9]+\b")


def script_mix(texts) -> dict[str, float]:
    """Share of texts with Arabic script / Latin / both / Arabizi-with-digits tokens."""
    texts = [str(t) for t in texts]
    n = max(len(texts), 1)
    ar = [bool(_ARABIC.search(t)) for t in texts]
    la = [bool(_LATIN.search(t)) for t in texts]
    az = [bool(_ARABIZI.search(t)) for t in texts]
    return {
        "arabic_script": sum(ar) / n,
        "latin": sum(la) / n,
        "both": sum(a and b for a, b in zip(ar, la, strict=True)) / n,
        "arabizi_digits": sum(az) / n,
    }
