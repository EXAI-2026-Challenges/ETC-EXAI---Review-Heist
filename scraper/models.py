"""Validated record types. Fields beyond review_id/text are provisional until recon (T1)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator


class Review(BaseModel):
    review_id: str
    text: str
    sentiment: str | None = None  # explicit label, if the archive has one
    rating: float | None = None  # star rating, if that's the label source instead
    extra: dict[str, Any] = Field(default_factory=dict)

    @field_validator("review_id", mode="before")
    @classmethod
    def _id_to_str(cls, v: Any) -> str:
        s = str(v).strip()
        if not s:
            raise ValueError("empty review_id")
        return s
