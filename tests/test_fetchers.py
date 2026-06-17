from __future__ import annotations

import pytest

from airline_chatbot.ingestion.fetchers import html_fetcher, pdf_fetcher


class _FakePlaywrightContextManager:
    def __init__(self, playwright: object) -> None:
        self._playwright = playwright

    def __enter__(self) -> object:
        return self._playwright

    def __exit__(self, exc_type: object, exc: object, tb: object) -> bool:
        return False


class _FakeBrowserType:
    def __init__(self, browser: object) -> None:
        self._browser = browser

    def launch(self, *, headless: bool) -> object:
        return self._browser


class _FakePlaywright:
    def __init__(self, browser: object) -> None:
        browser_type = _FakeBrowserType(browser)
        self.chromium = browser_type
        self.firefox = browser_type
        self.webkit = browser_type


class _FakeHtmlResponse:
    def __init__(self, status: int, headers: dict[str, str] | None = None) -> None:
        self.status = status
        self._headers = headers or {}

    @property
    def headers(self) -> dict[str, str]:
        return self._headers

    def header_value(self, name: str) -> str | None:
        return self._headers.get(name)


class _FakeHtmlPage:
    def __init__(
        self,
        *,
        behavior: _FakeHtmlResponse | Exception,
        html: str,
        final_url: str,
    ) -> None:
        self._behavior = behavior
        self._html = html
        self.url = final_url

    def goto(self, url: str, *, wait_until: str, timeout: int) -> _FakeHtmlResponse:
        del url, wait_until, timeout
        if isinstance(self._behavior, Exception):
            raise self._behavior
        return self._behavior

    def content(self) -> str:
        return self._html


class _FakeHtmlContext:
    def __init__(self, page: _FakeHtmlPage) -> None:
        self._page = page

    def new_page(self) -> _FakeHtmlPage:
        return self._page

    def close(self) -> None:
        return None


class _FakeHtmlBrowser:
    def __init__(self, contexts: list[_FakeHtmlContext]) -> None:
        self._contexts = contexts
        self.new_context_calls = 0

    def new_context(
        self,
        *,
        user_agent: str,
        locale: str,
        extra_http_headers: dict[str, str],
    ) -> _FakeHtmlContext:
        del user_agent, locale, extra_http_headers
        self.new_context_calls += 1
        return self._contexts.pop(0)

    def close(self) -> None:
        return None


class _FakeApiResponse:
    def __init__(
        self,
        *,
        status: int,
        headers: dict[str, str],
        body: bytes,
        url: str,
    ) -> None:
        self.status = status
        self.headers = headers
        self._body = body
        self.url = url

    def body(self) -> bytes:
        return self._body


class _FakeApiRequest:
    def __init__(self, behavior: _FakeApiResponse | Exception) -> None:
        self._behavior = behavior

    def get(self, url: str, *, timeout: int) -> _FakeApiResponse:
        del url, timeout
        if isinstance(self._behavior, Exception):
            raise self._behavior
        return self._behavior


class _FakePdfContext:
    def __init__(self, request: _FakeApiRequest) -> None:
        self.request = request

    def close(self) -> None:
        return None


class _FakePdfBrowser:
    def __init__(self, contexts: list[_FakePdfContext]) -> None:
        self._contexts = contexts

    def new_context(
        self,
        *,
        user_agent: str,
        locale: str,
        extra_http_headers: dict[str, str],
    ) -> _FakePdfContext:
        del user_agent, locale, extra_http_headers
        return self._contexts.pop(0)

    def close(self) -> None:
        return None


def _patch_html_playwright(
    monkeypatch: pytest.MonkeyPatch,
    browser: _FakeHtmlBrowser,
) -> None:
    fake_playwright = _FakePlaywright(browser)

    def _factory() -> _FakePlaywrightContextManager:
        return _FakePlaywrightContextManager(fake_playwright)

    monkeypatch.setattr(html_fetcher, "sync_playwright", _factory)


def _patch_pdf_playwright(
    monkeypatch: pytest.MonkeyPatch,
    browser: _FakePdfBrowser,
) -> None:
    fake_playwright = _FakePlaywright(browser)

    def _factory() -> _FakePlaywrightContextManager:
        return _FakePlaywrightContextManager(fake_playwright)

    monkeypatch.setattr(pdf_fetcher, "sync_playwright", _factory)


def test_html_fetcher_success(monkeypatch: pytest.MonkeyPatch) -> None:
    html = "<html><head><title>Regulamin</title></head><body><p>Tresc</p></body></html>"
    response = _FakeHtmlResponse(
        status=200,
        headers={"last-modified": "Thu, 01 Jan 1970 00:00:00 GMT"},
    )
    browser = _FakeHtmlBrowser(
        [
            _FakeHtmlContext(
                _FakeHtmlPage(
                    behavior=response,
                    html=html,
                    final_url="https://example.com/final",
                )
            )
        ]
    )
    _patch_html_playwright(monkeypatch, browser)

    fetcher = html_fetcher.HtmlFetcher(
        timeout_ms=500,
        max_retries=0,
        headless=True,
        locale="pl-PL",
        browser="chromium",
    )

    fetched = fetcher.fetch("https://example.com/start")

    assert fetched.http_status == 200
    assert fetched.final_url == "https://example.com/final"
    assert fetched.last_updated == "Thu, 01 Jan 1970 00:00:00 GMT"
    assert fetched.source_title == "Regulamin"
    assert fetched.content_length == len(fetched.raw_snapshot)
    assert "Tresc" in fetched.extracted_text


def test_html_fetcher_retries_for_403(monkeypatch: pytest.MonkeyPatch) -> None:
    browser = _FakeHtmlBrowser(
        [
            _FakeHtmlContext(
                _FakeHtmlPage(
                    behavior=_FakeHtmlResponse(status=403),
                    html="<html></html>",
                    final_url="https://example.com",
                )
            ),
            _FakeHtmlContext(
                _FakeHtmlPage(
                    behavior=_FakeHtmlResponse(status=403),
                    html="<html></html>",
                    final_url="https://example.com",
                )
            ),
        ]
    )
    _patch_html_playwright(monkeypatch, browser)
    monkeypatch.setattr(html_fetcher, "_sleep_before_retry", lambda **_: None)

    fetcher = html_fetcher.HtmlFetcher(
        timeout_ms=500,
        max_retries=1,
        headless=True,
        locale="pl-PL",
        browser="chromium",
    )

    with pytest.raises(RuntimeError, match="403"):
        fetcher.fetch("https://example.com/protected")

    assert browser.new_context_calls == 2


def test_html_fetcher_retries_for_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    class DummyTimeoutError(Exception):
        pass

    monkeypatch.setattr(html_fetcher, "PlaywrightTimeoutError", DummyTimeoutError)
    monkeypatch.setattr(html_fetcher, "_sleep_before_retry", lambda **_: None)

    success_response = _FakeHtmlResponse(status=200)
    browser = _FakeHtmlBrowser(
        [
            _FakeHtmlContext(
                _FakeHtmlPage(
                    behavior=DummyTimeoutError("timed out"),
                    html="",
                    final_url="https://example.com",
                )
            ),
            _FakeHtmlContext(
                _FakeHtmlPage(
                    behavior=success_response,
                    html="<html><body><p>OK content</p></body></html>",
                    final_url="https://example.com/final",
                )
            ),
        ]
    )
    _patch_html_playwright(monkeypatch, browser)

    fetcher = html_fetcher.HtmlFetcher(
        timeout_ms=500,
        max_retries=1,
        headless=True,
        locale="pl-PL",
        browser="chromium",
    )

    fetched = fetcher.fetch("https://example.com/timeout")

    assert fetched.http_status == 200
    assert browser.new_context_calls == 2


def test_pdf_fetcher_success(monkeypatch: pytest.MonkeyPatch) -> None:
    response = _FakeApiResponse(
        status=200,
        headers={
            "content-type": "application/pdf",
            "last-modified": "Thu, 01 Jan 1970 00:00:00 GMT",
        },
        body=b"%PDF-1.4 test content",
        url="https://example.com/rules.pdf",
    )
    browser = _FakePdfBrowser([_FakePdfContext(_FakeApiRequest(response))])
    _patch_pdf_playwright(monkeypatch, browser)
    monkeypatch.setattr(pdf_fetcher, "_extract_pdf_text", lambda _: "PDF text")

    fetcher = pdf_fetcher.PdfFetcher(
        timeout_ms=500,
        max_retries=0,
        headless=True,
        locale="pl-PL",
        browser="chromium",
    )

    fetched = fetcher.fetch("https://example.com/rules.pdf")

    assert fetched.http_status == 200
    assert fetched.final_url == "https://example.com/rules.pdf"
    assert fetched.last_updated == "Thu, 01 Jan 1970 00:00:00 GMT"
    assert fetched.extracted_text == "PDF text"


def test_pdf_fetcher_rejects_html_looking_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response = _FakeApiResponse(
        status=200,
        headers={"content-type": "text/html"},
        body=b"<html><body>blocked</body></html>",
        url="https://example.com/rules.pdf",
    )
    browser = _FakePdfBrowser([_FakePdfContext(_FakeApiRequest(response))])
    _patch_pdf_playwright(monkeypatch, browser)

    fetcher = pdf_fetcher.PdfFetcher(
        timeout_ms=500,
        max_retries=0,
        headless=True,
        locale="pl-PL",
        browser="chromium",
    )

    with pytest.raises(RuntimeError, match="Expected PDF response"):
        fetcher.fetch("https://example.com/rules.pdf")
