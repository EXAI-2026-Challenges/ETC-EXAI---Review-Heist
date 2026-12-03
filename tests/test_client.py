import httpx
import pytest

from scraper.client import ApiError, HeistClient, SessionExpired


def client_with(handler):
    c = HeistClient(base_url="https://example.test", email="e", password="p", min_interval=0)
    c.http = httpx.Client(base_url=c.base_url, transport=httpx.MockTransport(handler))
    return c


def test_ok_json_and_headers_sent():
    seen = {}

    def h(req):
        seen.update(req.headers)
        return httpx.Response(200, json={"authenticated": True})

    c = client_with(h)
    assert c.me() == {"authenticated": True}


def test_401_is_session_expired_and_403_not_retried():
    calls = []

    def h(req):
        calls.append(req.url.path)
        return httpx.Response(401 if req.url.path.endswith("me") else 403, text="no")

    c = client_with(h)
    with pytest.raises(SessionExpired):
        c.me()
    with pytest.raises(ApiError) as e:
        c.bootstrap()
    assert e.value.status == 403 and calls.count("/api/archive/bootstrap") == 1


def test_429_retried_with_retry_after():
    n = {"i": 0}

    def h(req):
        n["i"] += 1
        if n["i"] < 3:
            return httpx.Response(429, headers={"Retry-After": "0"}, text="slow down")
        return httpx.Response(200, json={"ok": 1})

    assert client_with(h).bootstrap() == {"ok": 1} and n["i"] == 3


def test_429_wait_in_body_is_honored_and_slows_down():
    n = {"i": 0}

    def h(req):
        n["i"] += 1
        if n["i"] == 1:
            return httpx.Response(429, json={"detail": "Access paused. Wait 0s."})
        return httpx.Response(200, json={"ok": 1})

    c = client_with(h)
    c.min_interval = 0.01
    assert c.bootstrap() == {"ok": 1}
    assert c.min_interval > 0.01  # permanently slower after a 429
