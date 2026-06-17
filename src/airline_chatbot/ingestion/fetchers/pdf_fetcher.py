from __future__ import annotations

import io
import random
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable
from urllib.parse import urlsplit

try:
    from playwright.sync_api import APIResponse  # pyright: ignore[reportMissingImports]
    from playwright.sync_api import Error as PlaywrightError  # pyright: ignore[reportMissingImports]
    from playwright.sync_api import Playwright  # pyright: ignore[reportMissingImports]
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
class FetchedPDF:
    source_title: str
    raw_snapshot: bytes
    extracted_text: str
    fetched_at: str
    last_updated: str | None
    http_status: int
    final_url: str
    content_length: int


class PdfFetcher:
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

    def fetch(self, url: str) -> FetchedPDF:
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
                    context = browser.new_context(
                        user_agent=_default_user_agent(),
                        locale=self._locale,
                        extra_http_headers=_request_headers(url, locale=self._locale),
                    )
                    try:
                        response = context.request.get(url, timeout=self._timeout_ms)
                        status = response.status
                        if status in RETRYABLE_STATUS_CODES:
                            raise _RetryableHttpStatusError(status)
                        if status >= 400:
                            raise RuntimeError(
                                f"Received non-success HTTP status: {status}"
                            )

                        raw_snapshot = response.body()
                        headers = _response_headers(response)
                        _validate_pdf_response(
                            headers=headers, raw_snapshot=raw_snapshot
                        )
                        extracted_text = _extract_pdf_text(raw_snapshot)
                        fetched_at = datetime.now(timezone.utc).isoformat()
                        title = _title_from_url(url)
                        last_updated = headers.get("last-modified")

                        return FetchedPDF(
                            source_title=title,
                            raw_snapshot=raw_snapshot,
                            extracted_text=extracted_text,
                            fetched_at=fetched_at,
                            last_updated=last_updated,
                            http_status=status,
                            final_url=_response_url(response, fallback=url),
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
        raise RuntimeError(f"Failed to fetch PDF from {url}: {last_error}")


class _RetryableHttpStatusError(RuntimeError):
    def __init__(self, status_code: int) -> None:
        super().__init__(f"Retryable HTTP status: {status_code}")
        self.status_code = status_code


def _extract_pdf_text(raw_content: bytes) -> str:
    try:
        from pypdf import PdfReader  # type: ignore
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "pypdf is required for PDF ingestion. Install dependencies with `pip install -e .`",
        ) from exc

    reader = PdfReader(io.BytesIO(raw_content))
    parts: list[str] = []
    for page in reader.pages:
        text = page.extract_text() or ""
        cleaned = " ".join(text.split())
        if cleaned:
            parts.append(cleaned)

    return "\n\n".join(parts).strip()


def _title_from_url(url: str) -> str:
    return url.rstrip("/").split("/")[-1] or "pdf-document"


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


def _request_headers(url: str, *, locale: str) -> dict[str, str]:
    parsed = urlsplit(url)
    origin = f"{parsed.scheme}://{parsed.netloc}"
    language_code = locale.split("-")[0]
    return {
        "Accept": "application/pdf,*/*;q=0.8",
        "Accept-Language": f"{locale},{language_code};q=0.9,en;q=0.7",
        "Cache-Control": "no-cache",
        "Pragma": "no-cache",
        "Referer": origin + "/",
        "Origin": origin,
    }


def _validate_pdf_response(*, headers: dict[str, str], raw_snapshot: bytes) -> None:
    content_type = headers.get("content-type", "").lower()
    if "application/pdf" in content_type:
        return

    if raw_snapshot.startswith(b"%PDF"):
        return

    snippet = raw_snapshot[:120].decode("utf-8", errors="ignore").replace("\n", " ")
    raise RuntimeError(
        "Expected PDF response but got "
        f"content-type='{content_type or 'unknown'}' snippet='{snippet}'",
    )


def _default_user_agent() -> str:
    return (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/126.0.0.0 Safari/537.36"
    )


def _response_headers(response: APIResponse) -> dict[str, str]:
    headers_obj = getattr(response, "headers", {})
    if callable(headers_obj):
        headers_obj = headers_obj()

    if not isinstance(headers_obj, dict):
        return {}
    return {str(key).lower(): str(value) for key, value in headers_obj.items()}


def _response_url(response: APIResponse, *, fallback: str) -> str:
    url = getattr(response, "url", None)
    if isinstance(url, str) and url.strip():
        return url
    return fallback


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
