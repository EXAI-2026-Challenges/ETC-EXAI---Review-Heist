"""HTTP client for the archive API: cookie session, polite rate limit, retries with backoff."""

from __future__ import annotations

import json as jsonlib
import logging
import os
import random
import re
import time
from typing import Any

import httpx
from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_random_exponential,
)

RETRY_STATUS = {429, 500, 502, 503, 504, 599}  # 599: timeout or network error
log = logging.getLogger("client")
DEFAULT_BASE_URL = "https://heist.etclub.online"


class SessionExpired(Exception):
    pass


class ApiError(Exception):
    def __init__(self, status: int, body: str):
        super().__init__(f"HTTP {status}: {body[:300]}")
        self.status = status


def _retryable(exc: BaseException) -> bool:
    if isinstance(exc, ApiError):
        return exc.status in RETRY_STATUS
    return isinstance(exc, httpx.TransportError)


def _wait(retry_state) -> float:
    """Honor Retry-After when the server sends it, else exponential backoff + jitter."""
    exc = retry_state.outcome.exception()
    ra = getattr(exc, "retry_after", None)
    wait = ra if ra is not None else wait_random_exponential(multiplier=1, max=60)(retry_state)
    log.warning("retry %d after %s; waiting %.1fs", retry_state.attempt_number,
                str(exc)[:120], wait)
    return wait


class HeistClient:
    def __init__(
        self,
        base_url: str | None = None,
        email: str | None = None,
        password: str | None = None,
        min_interval: float = 3.0,
        timeout: float = 30.0,
        max_interval: float = 15.0,
    ):
        base_url = base_url or os.environ.get("HEIST_BASE_URL") or DEFAULT_BASE_URL
        self.base_url = base_url.rstrip("/")
        self.email = email or os.environ.get("HEIST_USERNAME")
        self.password = password or os.environ.get("HEIST_PASSWORD")
        self.min_interval = min_interval
        self.timeout = timeout
        self.max_interval = max_interval
        self._last = 0.0
        self.http = httpx.Client(
            base_url=self.base_url,
            timeout=timeout,
            headers={"Content-Type": "application/json", "X-Review-Heist": "web"},
            follow_redirects=False,
        )

    def close(self) -> None:
        self.http.close()

    def _throttle(self) -> None:
        # +0-50% jitter so requests never come at a fixed machine rhythm
        target = self.min_interval * (1 + random.random() * 0.5)
        gap = target - (time.monotonic() - self._last)
        if gap > 0:
            time.sleep(gap)
        self._last = time.monotonic()

    @retry(retry=retry_if_exception(_retryable), wait=_wait, stop=stop_after_attempt(8),
           reraise=True)
    def _call(self, method: str, path: str, json: Any = None) -> dict:
        self._throttle()
        status, headers, text = self._send(method, path, json)
        if status == 401:
            raise SessionExpired(path)
        if status >= 400:
            err = ApiError(status, text)
            ra = headers.get("retry-after")
            if ra and ra.isdigit():
                err.retry_after = float(ra)
            elif m := re.search(r"[Ww]ait (\d+(?:\.\d+)?)\s*s", text):
                err.retry_after = float(m.group(1)) + 1.0
            if status == 429:  # back off for good, not just for this call
                self.min_interval = min(self.min_interval * 2, self.max_interval)
                log.warning("rate limited: min interval now %.1fs", self.min_interval)
            raise err
        return jsonlib.loads(text) if text else {}

    def _send(self, method: str, path: str, json: Any) -> tuple[int, dict, str]:
        resp = self.http.request(method, path, json=json)
        return resp.status_code, {k.lower(): v for k, v in resp.headers.items()}, resp.text

    def login(self) -> dict:
        if not (self.email and self.password):
            raise RuntimeError("set HEIST_USERNAME / HEIST_PASSWORD in .env")
        return self._call("POST", "/api/session/login",
                          {"email": self.email, "password": self.password})

    def me(self) -> dict:
        return self._call("GET", "/api/session/me")

    def bootstrap(self) -> dict:
        return self._call("GET", "/api/archive/bootstrap")

    def page(self, cursor: str, flow_token: str) -> dict:
        return self._call("POST", "/api/archive/page", {"cursor": cursor, "flowToken": flow_token})

    def reveal(self, review_token: str, flow_token: str) -> dict:
        return self._call("POST", "/api/archive/reveal",
                          {"reviewToken": review_token, "flowToken": flow_token})
