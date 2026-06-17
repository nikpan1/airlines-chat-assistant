from __future__ import annotations

import random
import re
import time
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable
from urllib.parse import urlsplit

try:
    from playwright.sync_api import Error as PlaywrightError  # pyright: ignore[reportMissingImports]
    from playwright.sync_api import Playwright  # pyright: ignore[reportMissingImports]
    from playwright.sync_api import Response  # pyright: ignore[reportMissingImports]
    from playwright.sync_api import TimeoutError as PlaywrightTimeoutError  # pyright: ignore[reportMissingImports]
    from playwright.sync_api import sync_playwright  # pyright: ignore[reportMissingImports]
except ModuleNotFoundError as exc:  # pragma: no cover - import error path
    PlaywrightError = Exception  # type: ignore[assignment]
    PlaywrightTimeoutError = TimeoutError
    sync_playwright = None
    _PLAYWRIGHT_IMPORT_ERROR: Exception | None = exc
else:
    _PLAYWRIGHT_IMPORT_ERROR = None

RETRYABLE_STATUS_CODES = {403, 408, 425, 429, 500, 502, 503, 504}


@dataclass(frozen=True)
class FetchedHTML:
    source_title: str
    raw_snapshot: bytes
    extracted_text: str
    fetched_at: str
    last_updated: str | None
    http_status: int
    final_url: str
    content_length: int


class HtmlFetcher:
    def __init__(
        self,
        *,
        timeout_ms: int,
        max_retries: int,
        headless: bool,
        locale: str,
        browser: str,
    ) -> None:
        self._timeout_ms = timeout_ms
        self._max_retries = max_retries
        self._headless = headless
        self._locale = locale
        self._browser = browser

    def fetch(self, url: str) -> FetchedHTML:
        profiles = _header_profiles()
        last_error: Exception | None = None

        playwright_factory = _playwright_factory()
        with playwright_factory() as playwright:
            browser_type = _select_browser(playwright, browser_name=self._browser)
            browser = _launch_browser(
                browser_type=browser_type,
                headless=self._headless,
                browser_name=self._browser,
            )
            try:
                for attempt in range(self._max_retries + 1):
                    profile = profiles[attempt % len(profiles)]
                    headers = _request_headers(
                        url=url,
                        profile=profile,
                        locale=self._locale,
                    )
                    context = browser.new_context(
                        user_agent=profile["User-Agent"],
                        locale=self._locale,
                        extra_http_headers=headers,
                    )

                    try:
                        page = context.new_page()
                        response = page.goto(
                            url,
                            wait_until="domcontentloaded",
                            timeout=self._timeout_ms,
                        )
                        if response is None:
                            raise RuntimeError(
                                "Navigation finished without an HTTP response"
                            )

                        status = response.status
                        if status in RETRYABLE_STATUS_CODES:
                            raise _RetryableHttpStatusError(status)
                        if status >= 400:
                            raise RuntimeError(
                                f"Received non-success HTTP status: {status}"
                            )

                        html = page.content()
                        raw_snapshot = html.encode("utf-8", errors="ignore")
                        title = _extract_title(html)
                        extracted_text = _extract_main_text(html)
                        fetched_at = datetime.now(timezone.utc).isoformat()
                        last_updated = _response_header(response, "last-modified")

                        return FetchedHTML(
                            source_title=title,
                            raw_snapshot=raw_snapshot,
                            extracted_text=extracted_text,
                            fetched_at=fetched_at,
                            last_updated=last_updated,
                            http_status=status,
                            final_url=page.url,
                            content_length=len(raw_snapshot),
                        )
                    except Exception as exc:  # pragma: no cover - network fail path
                        last_error = exc
                        if not _should_retry(
                            exc=exc,
                            attempt=attempt,
                            max_retries=self._max_retries,
                        ):
                            break
                        _sleep_before_retry(
                            attempt=attempt,
                            max_retries=self._max_retries,
                        )
                    finally:
                        context.close()
            finally:
                browser.close()

        assert last_error is not None
        raise RuntimeError(f"Failed to fetch HTML from {url}: {last_error}")


class _RetryableHttpStatusError(RuntimeError):
    def __init__(self, status_code: int) -> None:
        super().__init__(f"Retryable HTTP status: {status_code}")
        self.status_code = status_code


def _extract_title(html: str) -> str:
    match = re.search(
        r"<title[^>]*>(.*?)</title>", html, flags=re.IGNORECASE | re.DOTALL
    )
    if not match:
        return "Untitled"
    return _cleanup_text(match.group(1)) or "Untitled"


def _extract_main_text(html: str) -> str:
    without_script = re.sub(
        r"<script.*?</script>", " ", html, flags=re.IGNORECASE | re.DOTALL
    )
    without_style = re.sub(
        r"<style.*?</style>", " ", without_script, flags=re.IGNORECASE | re.DOTALL
    )
    without_boilerplate = re.sub(
        r"<(nav|footer|noscript|svg|form|button|aside).*?</\1>",
        " ",
        without_style,
        flags=re.IGNORECASE | re.DOTALL,
    )
    normalized_blocks = re.sub(
        r"</(p|div|li|h1|h2|h3|h4|h5|h6|section|article)>",
        "\n",
        without_boilerplate,
        flags=re.IGNORECASE,
    )
    text_only = re.sub(r"<[^>]+>", " ", normalized_blocks)
    return _cleanup_text(text_only)


def _cleanup_text(value: str) -> str:
    collapsed_spaces = re.sub(r"[ \t\r\f\v]+", " ", value)
    collapsed_newlines = re.sub(r"\n{3,}", "\n\n", collapsed_spaces)
    return collapsed_newlines.strip()


def _should_retry(*, exc: Exception, attempt: int, max_retries: int) -> bool:
    if attempt >= max_retries:
        return False

    if isinstance(exc, _RetryableHttpStatusError):
        return True
    if isinstance(exc, PlaywrightTimeoutError):
        return True
    if isinstance(exc, PlaywrightError):
        return _looks_like_transient_playwright_error(str(exc))
    if isinstance(exc, OSError):
        return True

    return False


def _sleep_before_retry(*, attempt: int, max_retries: int) -> None:
    if attempt >= max_retries:
        return
    backoff_seconds = min(1.2 * (2**attempt), 12.0)
    jitter = random.uniform(0.0, 0.4)
    time.sleep(backoff_seconds + jitter)


def _header_profiles() -> list[dict[str, str]]:
    return [
        {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/126.0.0.0 Safari/537.36"
            ),
            "sec-ch-ua": '"Chromium";v="126", "Not.A/Brand";v="8", "Google Chrome";v="126"',
            "sec-ch-ua-mobile": "?0",
            "sec-ch-ua-platform": '"Windows"',
            "Sec-Fetch-Dest": "document",
            "Sec-Fetch-Mode": "navigate",
            "Sec-Fetch-Site": "same-origin",
            "Upgrade-Insecure-Requests": "1",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "pl-PL,pl;q=0.9,en-US;q=0.8,en;q=0.7",
            "Cache-Control": "no-cache",
            "Pragma": "no-cache",
        },
        {
            "User-Agent": (
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                "AppleWebKit/605.1.15 (KHTML, like Gecko) "
                "Version/17.5 Safari/605.1.15"
            ),
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "pl,en;q=0.8",
            "Cache-Control": "max-age=0",
            "Sec-Fetch-Dest": "document",
            "Sec-Fetch-Mode": "navigate",
            "Sec-Fetch-Site": "same-origin",
        },
        {
            "User-Agent": (
                "Mozilla/5.0 (X11; Linux x86_64; rv:127.0) Gecko/20100101 Firefox/127.0"
            ),
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "pl,en;q=0.8",
            "Cache-Control": "max-age=0",
            "Pragma": "no-cache",
        },
    ]


def _request_headers(
    *, url: str, profile: dict[str, str], locale: str
) -> dict[str, str]:
    parsed = urlsplit(url)
    origin = f"{parsed.scheme}://{parsed.netloc}"
    language_code = locale.split("-")[0]
    headers = {key: value for key, value in profile.items() if key != "User-Agent"}
    headers["Accept-Language"] = f"{locale},{language_code};q=0.9,en;q=0.7"
    headers["Referer"] = origin + "/"
    headers["Origin"] = origin
    return headers


def _playwright_factory() -> Callable[[], Any]:
    if sync_playwright is None:
        raise RuntimeError(
            "playwright is required for ingestion fetchers. "
            "Install dependencies with `pip install -e .` and install browser binaries "
            "with `python -m playwright install chromium`.",
        ) from _PLAYWRIGHT_IMPORT_ERROR
    return sync_playwright


def _select_browser(playwright: Playwright, *, browser_name: str) -> Any:
    available = {
        "chromium": playwright.chromium,
        "firefox": playwright.firefox,
        "webkit": playwright.webkit,
    }
    browser_type = available.get(browser_name)
    if browser_type is None:
        supported = ", ".join(sorted(available))
        raise ValueError(
            f"Unsupported browser '{browser_name}'. Supported browsers: {supported}"
        )
    return browser_type


def _launch_browser(*, browser_type: Any, headless: bool, browser_name: str) -> Any:
    try:
        return browser_type.launch(headless=headless)
    except Exception as exc:  # pragma: no cover - runtime environment specific
        lowered = str(exc).lower()
        if "executable" in lowered and "doesn't exist" in lowered:
            raise RuntimeError(
                f"Playwright browser '{browser_name}' is not installed. "
                "Run `python -m playwright install chromium`.",
            ) from exc
        raise


def _response_header(response: Response, name: str) -> str | None:
    with suppress(Exception):
        value = response.header_value(name)
        if value:
            return value

    headers_obj = getattr(response, "headers", {})
    if callable(headers_obj):
        headers_obj = headers_obj()

    if isinstance(headers_obj, dict):
        lowered = {str(key).lower(): str(value) for key, value in headers_obj.items()}
        return lowered.get(name.lower())

    return None


def _looks_like_transient_playwright_error(message: str) -> bool:
    lowered = message.lower()
    return any(
        hint in lowered
        for hint in (
            "net::err",
            "connection reset",
            "connection refused",
            "connection aborted",
            "timed out",
        )
    )
