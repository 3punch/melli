"""Small, dependency-free client for the Bale Bot API.

Bale's API is Telegram-compatible, but this module intentionally implements only
the methods used by the bot.  Tokens are kept out of error messages because they
are credentials and can otherwise end up in CI logs.
"""

from __future__ import annotations

import json
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen


class BaleError(RuntimeError):
    """An API, network, or response-format error from Bale."""


class BaleClient:
    def __init__(
        self,
        token: str,
        *,
        api_base: str = "https://tapi.bale.ai",
        file_base: str | None = None,
        user_agent: str = "melli-bale-qwen3vl/1.0",
    ) -> None:
        token = token.strip()
        if not token:
            raise ValueError("BALE_BOT_TOKEN is required")
        self.token = token
        self.api_base = api_base.rstrip("/")
        self.file_base = (file_base or f"{self.api_base}/file").rstrip("/")
        self.user_agent = user_agent

    def _method_url(self, method: str) -> str:
        return f"{self.api_base}/bot{self.token}/{method}"

    @staticmethod
    def _error_detail(raw: bytes) -> str:
        try:
            payload = json.loads(raw.decode("utf-8", errors="replace"))
            if isinstance(payload, dict):
                return str(payload.get("description") or payload)[:500]
        except (ValueError, TypeError):
            pass
        return raw.decode("utf-8", errors="replace")[:500]

    def _redact(self, detail: str) -> str:
        # Bale normally returns a short description, but redact defensively in
        # case an upstream proxy includes the request URL in an error.
        return detail.replace(self.token, "[redacted]") if self.token else detail

    def call(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        http_timeout: float = 30,
    ) -> Any:
        """Call a Bale method using its JSON POST interface."""
        body = json.dumps(params or {}, ensure_ascii=False).encode("utf-8")
        request = Request(
            self._method_url(method),
            data=body,
            headers={
                "Content-Type": "application/json; charset=utf-8",
                "Accept": "application/json",
                "User-Agent": self.user_agent,
            },
            method="POST",
        )
        try:
            with urlopen(request, timeout=http_timeout) as response:
                raw = response.read()
        except HTTPError as exc:
            try:
                detail = self._error_detail(exc.read())
            except Exception:
                detail = "unable to read error response"
            raise BaleError(f"Bale {method} returned HTTP {exc.code}: {self._redact(detail)}") from None
        except (URLError, TimeoutError, OSError) as exc:
            # Do not stringify the exception: urllib errors can contain the URL,
            # and the URL contains the bot token.
            raise BaleError(
                f"Bale {method} network error ({type(exc).__name__})"
            ) from None

        try:
            payload = json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            raise BaleError(f"Bale {method} returned invalid JSON") from None
        if not isinstance(payload, dict):
            raise BaleError(f"Bale {method} returned an unexpected response")
        if not payload.get("ok"):
            code = payload.get("error_code", "unknown")
            description = self._redact(str(payload.get("description", "unknown error")))
            raise BaleError(f"Bale {method} failed ({code}): {description}")
        return payload.get("result")

    def get_me(self) -> dict[str, Any]:
        result = self.call("getMe")
        if not isinstance(result, dict):
            raise BaleError("Bale getMe returned an unexpected result")
        return result

    def get_webhook_info(self) -> dict[str, Any]:
        result = self.call("getWebhookInfo")
        return result if isinstance(result, dict) else {}

    def ensure_polling(self) -> None:
        """Disable a webhook without discarding updates queued by Bale."""
        info = self.get_webhook_info()
        if info.get("url"):
            self.call("deleteWebhook", {"drop_pending_updates": False})

    def get_updates(
        self,
        *,
        offset: int | None = None,
        timeout: int = 30,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {"timeout": max(0, int(timeout)), "limit": limit}
        if offset is not None:
            params["offset"] = offset
        # The HTTP timeout must be longer than Bale's long-poll timeout.
        result = self.call(
            "getUpdates", params, http_timeout=max(35, float(timeout) + 20)
        )
        if result is None:
            return []
        if not isinstance(result, list):
            raise BaleError("Bale getUpdates returned a non-list result")
        return [item for item in result if isinstance(item, dict)]

    def get_file(self, file_id: str) -> dict[str, Any]:
        result = self.call("getFile", {"file_id": file_id})
        if not isinstance(result, dict) or not result.get("file_path"):
            raise BaleError("Bale getFile did not return a file_path")
        return result

    def download_file(self, file_path: str, *, max_bytes: int = 20 * 1024 * 1024) -> bytes:
        """Download a file, refusing responses larger than Bale's 20 MB limit."""
        # file_path is a path, not a URL.  Quote it while preserving slashes.
        url = f"{self.file_base}/bot{self.token}/{quote(file_path, safe='/')}"
        request = Request(url, headers={"User-Agent": self.user_agent})
        try:
            with urlopen(request, timeout=60) as response:
                # read(n) bounds memory use even if the server ignores the limit.
                data = response.read(max_bytes + 1)
        except HTTPError as exc:
            raise BaleError(f"Bale file download returned HTTP {exc.code}") from None
        except (URLError, TimeoutError, OSError) as exc:
            raise BaleError(
                f"Bale file download network error ({type(exc).__name__})"
            ) from None
        if len(data) > max_bytes:
            raise BaleError(f"Bale image exceeds the {max_bytes}-byte download limit")
        if not data:
            raise BaleError("Bale returned an empty image file")
        return data

    def send_message(
        self,
        chat_id: int | str,
        text: str,
        *,
        reply_to_message_id: int | None = None,
    ) -> Any:
        if not text:
            raise ValueError("Cannot send an empty message")
        params: dict[str, Any] = {"chat_id": chat_id, "text": text}
        if reply_to_message_id is not None:
            params["reply_to_message_id"] = reply_to_message_id
        return self.call("sendMessage", params)
