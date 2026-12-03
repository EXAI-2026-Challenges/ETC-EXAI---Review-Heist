"""Same API as HeistClient, but every call runs inside a real browser page (Playwright),
exactly like the site's own frontend: fetch(path, {credentials: "include",
headers: {"Content-Type": "application/json", "X-Review-Heist": "web"}}).

No stealth or fingerprint tricks: it is an ordinary automated Firefox/Chromium. If the server
refuses that too, ask the organizers instead of working around it.
"""

from __future__ import annotations

from typing import Any

from scraper.client import HeistClient

_FETCH_JS = """
async ([method, path, body, timeoutMs]) => {
  const init = {method, credentials: "include", signal: AbortSignal.timeout(timeoutMs),
                headers: {"Content-Type": "application/json", "X-Review-Heist": "web"}};
  if (body !== null) init.body = JSON.stringify(body);
  let r;
  try { r = await fetch(path, init); }
  catch (e) { return {status: 599, headers: {}, text: `network/timeout: ${e}`}; }
  const headers = {};
  r.headers.forEach((v, k) => { headers[k.toLowerCase()] = v; });
  return {status: r.status, headers, text: await r.text()};
}
"""


class BrowserClient(HeistClient):
    def __init__(self, *, browser: str = "firefox", headless: bool = True,
                 user_data_dir: str | None = None, **kw):
        super().__init__(**kw)
        self.http.close()  # not used; all traffic goes through the page
        from playwright.sync_api import sync_playwright

        self._pw = sync_playwright().start()
        engine = getattr(self._pw, browser)
        if user_data_dir:  # keeps cookies between runs, so we don't log in every time
            self._ctx = engine.launch_persistent_context(user_data_dir, headless=headless)
            self._browser = None
        else:
            self._browser = engine.launch(headless=headless)
            self._ctx = self._browser.new_context()
        self._page = self._ctx.pages[0] if self._ctx.pages else self._ctx.new_page()
        self._page.goto(self.base_url + "/", wait_until="domcontentloaded")

    def _send(self, method: str, path: str, json: Any) -> tuple[int, dict, str]:
        if not self._page.url.startswith(self.base_url):
            self._page.goto(self.base_url + "/", wait_until="domcontentloaded")
        r = self._page.evaluate(_FETCH_JS, [method, path, json, int(self.timeout * 1000)])
        return r["status"], r["headers"], r["text"]

    def close(self) -> None:
        try:
            self._ctx.close()
            if self._browser:
                self._browser.close()
        finally:
            self._pw.stop()
