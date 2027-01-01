"""Bale bot with local Qwen3-VL text and image understanding."""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from contextlib import contextmanager
from typing import Any, Iterator

from .bale import BaleClient, BaleError
from .images import ImageInputError, prepare_image
from .model import LlamaServer, ModelClient, ModelError
from .state import StateError, StateStore

LOGGER = logging.getLogger("melli")

WELCOME = (
    "سلام! من یک دستیار فارسی با Qwen3-VL هستم. "
    "متن یا تصویری بفرستید تا آن را بررسی کنم."
)
HELP = "لطفاً یک متن یا تصویر بفرستید. می‌توانید از /start هم استفاده کنید."
SYSTEM_PROMPT = (
    "شما یک دستیار مفید و دقیق فارسی هستید. پاسخ‌ها را واضح، کوتاه و به فارسی بنویس. "
    "اگر تصویر همراه پیام است، آن را با دقت بررسی کنید و دربارهٔ محتوای واقعی تصویر پاسخ دهید. "
    "اگر چیزی در تصویر واضح نیست، حدس نزنید و این موضوع را بگویید."
)
MAX_REPLY_CHARS = 3900


def _env_int(name: str, default: int, *, minimum: int = 0) -> int:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"{name} must be an integer") from None
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return value


def _env_float(name: str, default: float, *, minimum: float = 0) -> float:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"{name} must be a number") from None
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return value


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _command(text: str) -> str:
    if not text:
        return ""
    first = text.strip().split(maxsplit=1)[0]
    return first.split("@", 1)[0].lower()


def _image_reference(message: dict[str, Any]) -> dict[str, Any] | None:
    """Choose the largest available photo, with image documents as a fallback."""
    photos = message.get("photo")
    candidates = [
        photo
        for photo in (photos if isinstance(photos, list) else [])
        if isinstance(photo, dict) and photo.get("file_id")
    ]
    if candidates:
        def score(photo: dict[str, Any]) -> tuple[int, int]:
            width = photo.get("width") or 0
            height = photo.get("height") or 0
            size = photo.get("file_size") or 0
            return (int(width) * int(height), int(size))

        return max(candidates, key=score)

    document = message.get("document")
    if isinstance(document, dict) and document.get("file_id"):
        mime = str(document.get("mime_type") or "").lower()
        filename = str(document.get("file_name") or "").lower()
        if mime.startswith("image/") or filename.endswith(
            (".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp")
        ):
            return document
    return None


class BaleBot:
    def __init__(
        self,
        bale: BaleClient,
        model: ModelClient,
        state: StateStore,
        *,
        run_seconds: float = 19800,
        once: bool = False,
        poll_timeout: int = 30,
        max_tokens: int = 512,
        max_image_dimension: int = 1568,
    ) -> None:
        self.bale = bale
        self.model = model
        self.state = state
        self.offset = state.offset
        self.run_seconds = run_seconds
        self.once = once
        self.poll_timeout = max(1, int(poll_timeout))
        self.max_tokens = max_tokens
        self.max_image_dimension = max_image_dimension

    def _reply(self, message: dict[str, Any], text: str) -> None:
        chat = message.get("chat")
        chat_id = chat.get("id") if isinstance(chat, dict) else None
        if chat_id is None:
            raise BaleError("Received a message without a chat id")
        message_id = message.get("message_id")
        self.bale.send_message(
            chat_id,
            text,
            reply_to_message_id=message_id if isinstance(message_id, int) else None,
        )

    def _messages_for(
        self, message: dict[str, Any], image_url: str | None = None
    ) -> list[dict[str, Any]]:
        text = str(message.get("text") or message.get("caption") or "").strip()
        if image_url is not None:
            prompt = "کاربر یک تصویر فرستاده است. تصویر را بررسی کن و به درخواست یا زیرنویس کاربر پاسخ بده."
            if text:
                prompt += f"\nمتن یا زیرنویس کاربر: {text}"
            else:
                prompt += "\nیک توضیح کوتاه و مفید از تصویر بده."
            content: str | list[dict[str, Any]] = [
                {"type": "image_url", "image_url": {"url": image_url}},
                {"type": "text", "text": prompt},
            ]
        else:
            if not text:
                raise ValueError("Text message is empty")
            content = [{"type": "text", "text": text}]
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": content},
        ]

    def _handle_message(self, message: dict[str, Any]) -> None:
        sender = message.get("from")
        if isinstance(sender, dict) and sender.get("is_bot"):
            return

        text = str(message.get("text") or "").strip()
        image = _image_reference(message)
        command = _command(text) if image is None else ""
        if command in {"/start", "/help"}:
            self._reply(message, WELCOME if command == "/start" else HELP)
            return

        if image is not None:
            try:
                file_info = self.bale.get_file(str(image["file_id"]))
                raw = self.bale.download_file(str(file_info["file_path"]))
                image_url = prepare_image(raw, max_dimension=self.max_image_dimension)
            except ImageInputError as exc:
                LOGGER.warning("Image could not be processed: %s", exc)
                self._reply(message, "تصویر را نتوانستم خوانم؛ لطفاً تصویر JPG یا PNG دیگری بفرستید.")
                return
            messages = self._messages_for(message, image_url)
        else:
            if not text:
                self._reply(message, HELP)
                return
            messages = self._messages_for(message)

        # Model/network errors deliberately propagate.  The offset is not advanced
        # for this update, so the next run retries it instead of losing a message.
        answer = self.model.chat(messages, max_tokens=self.max_tokens)
        if len(answer) > MAX_REPLY_CHARS:
            answer = answer[: MAX_REPLY_CHARS - 2] + "\n…"
        self._reply(message, answer)

    def _process_update(self, update: dict[str, Any]) -> int:
        update_id = update.get("update_id")
        if isinstance(update_id, bool) or not isinstance(update_id, int):
            raise BaleError("Bale update has no valid update_id")
        message = update.get("message")
        if isinstance(message, dict):
            self._handle_message(message)
        return update_id + 1

    def _process_batch(
        self, updates: list[dict[str, Any]], *, deadline: float | None = None
    ) -> None:
        ordered = sorted(
            updates,
            key=lambda item: item.get("update_id") if isinstance(item.get("update_id"), int) else -1,
        )
        starting_offset = self.offset
        processed = False
        stopped_for_deadline = False
        for update in ordered:
            if deadline is not None and time.monotonic() >= deadline:
                # Leave the rest of this batch unconfirmed.  The next run will
                # fetch it again; no update is acknowledged before processing.
                stopped_for_deadline = True
                break
            update_id = update.get("update_id")
            if isinstance(update_id, int) and self.offset is not None and update_id < self.offset:
                # Defensive filter for a server that returns an already confirmed
                # update; normal Bale behavior is handled by offset below.
                continue
            next_offset = self._process_update(update)
            self.offset = next_offset if self.offset is None else max(self.offset, next_offset)
            processed = True
            # Save after every update.  If the job is killed, the last fully
            # processed update is not needlessly replayed on the next run.
            self.state.save_offset(self.offset)
        if (
            ordered
            and not processed
            and not stopped_for_deadline
            and self.offset == starting_offset
        ):
            # Avoid a busy loop if a non-compliant server keeps returning old
            # updates.  A real Bale offset response should not take this path.
            raise BaleError("Bale returned only already confirmed updates")

    def _poll(self, timeout: int, *, deadline: float | None = None) -> bool:
        updates = self.bale.get_updates(offset=self.offset, timeout=timeout)
        if not updates:
            return False
        self._process_batch(updates, deadline=deadline)
        return True

    def _confirm_processed(self) -> None:
        """Confirm processed updates without acknowledging newly arrived ones.

        Bale/Telegram confirms updates *below* the supplied offset.  Updates at
        or above it are returned but remain pending, so they are deliberately
        left for the next run instead of being processed after the time budget.
        """
        if self.offset is not None:
            self.bale.get_updates(offset=self.offset, timeout=0, limit=1)

    def _drain(self, max_rounds: int) -> None:
        """Drain currently available updates with zero-timeout polls.

        An empty response with the current offset confirms the preceding batch.
        If new updates keep arriving, the round limit leaves them for the next run
        rather than allowing a busy bot to run forever.
        """
        for _ in range(max_rounds):
            if not self._poll(timeout=0):
                return

    def run(self) -> None:
        self.bale.ensure_polling()
        self.state.touch()
        LOGGER.info("Bale bot started; offset=%s", self.offset)

        if self.once:
            self._drain(max_rounds=100)
            LOGGER.info("One-shot drain finished; offset=%s", self.offset)
            return

        deadline = time.monotonic() + self.run_seconds
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            # Leave a small margin for the final confirmation request.  The
            # batch processor also checks this deadline between messages.
            timeout = min(self.poll_timeout, max(0, int(remaining) - 1))
            if timeout == 0 and remaining < 1:
                break
            self._poll(timeout=timeout, deadline=deadline)

        # One final request confirms the last processed batch.  Any updates it
        # returns are newer than the offset and stay pending for the next run.
        self._confirm_processed()
        LOGGER.info("Polling window finished; offset=%s", self.offset)


@contextmanager
def _model_context() -> Iterator[ModelClient]:
    """Use an existing server when MODEL_SERVER_URL is set, else start one."""
    external_url = os.getenv("MODEL_SERVER_URL", "").strip()
    if external_url:
        yield ModelClient(
            external_url,
            model_name=os.getenv("MODEL_NAME", "qwen3-vl-8b"),
            request_timeout=_env_float("MODEL_REQUEST_TIMEOUT", 300, minimum=1),
        )
        return

    server = LlamaServer(
        binary=os.getenv("LLAMA_SERVER", ".cache/llama.cpp/llama-server"),
        model_path=os.getenv(
            "MODEL_PATH", ".cache/models/Qwen3VL-8B-Instruct-Q4_K_M.gguf"
        ),
        mmproj_path=os.getenv(
            "MMPROJ_PATH", ".cache/models/mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf"
        ),
        port=_env_int("MODEL_PORT", 0),
        context_size=_env_int("MODEL_CONTEXT_SIZE", 8192, minimum=512),
        image_max_tokens=_env_int("MODEL_IMAGE_MAX_TOKENS", 2048, minimum=64),
        threads=_env_int("MODEL_THREADS", 0) or None,
        startup_timeout=_env_float("MODEL_STARTUP_TIMEOUT", 600, minimum=1),
        request_timeout=_env_float("MODEL_REQUEST_TIMEOUT", 300, minimum=1),
        log_path=os.getenv("MODEL_LOG_PATH", ".run/llama-server.log"),
        model_name=os.getenv("MODEL_NAME", "qwen3-vl-8b"),
    )
    with server:
        if server.client is None:  # defensive; start() always sets it
            raise ModelError("llama-server did not create a client")
        yield server.client


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true", help="drain queued updates and exit")
    parser.add_argument("--run-seconds", type=float, help="override BOT_RUN_SECONDS")
    parser.add_argument("--state-file", help="override BOT_STATE_FILE")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    try:
        token = os.environ["BALE_BOT_TOKEN"]
        bale = BaleClient(
            token,
            api_base=os.getenv("BALE_API_BASE", "https://tapi.bale.ai"),
            file_base=os.getenv("BALE_FILE_BASE") or None,
        )
        state = StateStore(args.state_file or os.getenv("BOT_STATE_FILE", "state/bale_state.json"))
        run_seconds = (
            args.run_seconds
            if args.run_seconds is not None
            else _env_float("BOT_RUN_SECONDS", 19800)
        )
        if run_seconds < 0:
            raise ValueError("--run-seconds/BOT_RUN_SECONDS must not be negative")
        once = args.once or _env_bool("BOT_ONCE")
        poll_timeout = _env_int("BALE_POLL_TIMEOUT", 30, minimum=1)
        max_tokens = _env_int("MODEL_MAX_TOKENS", 512, minimum=1)
        max_image_dimension = _env_int("MAX_IMAGE_DIMENSION", 1568, minimum=256)

        # Validate credentials and disable any old webhook before loading a
        # multi-gigabyte model locally.  Otherwise Bale could deliver updates to
        # that webhook while the model is starting.
        bale.get_me()
        bale.ensure_polling()
        model_started = time.monotonic()
        with _model_context() as model:
            if not once:
                # The workflow's time budget includes model loading, not just
                # the long-polling loop.
                run_seconds = max(0.0, run_seconds - (time.monotonic() - model_started))
            bot = BaleBot(
                bale,
                model,
                state,
                run_seconds=run_seconds,
                once=once,
                poll_timeout=poll_timeout,
                max_tokens=max_tokens,
                max_image_dimension=max_image_dimension,
            )
            bot.run()
        return 0
    except (BaleError, ModelError, StateError, ValueError, KeyError, OSError) as exc:
        # Do not print environment variables or request URLs; BALE_BOT_TOKEN is
        # present in Bale URLs and must never appear in CI logs.
        LOGGER.error("%s", exc)
        return 1
    except KeyboardInterrupt:
        LOGGER.info("Stopped by user")
        return 130


if __name__ == "__main__":
    sys.exit(main())
