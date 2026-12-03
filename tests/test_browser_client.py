from scraper.browser_client import BrowserClient
from scraper.client import HeistClient


def test_api_method_not_shadowed_by_playwright_page():
    # BrowserClient keeps the Playwright page in _page; .page must stay the API method
    assert BrowserClient.page is HeistClient.page
    src = open("scraper/browser_client.py").read()
    assert "self.page " not in src and "self.page=" not in src
