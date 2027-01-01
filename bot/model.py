"""Local llama.cpp server management and its OpenAI-compatible client."""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import time
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class ModelError(RuntimeError):
    pass


class ModelClient:
    """Client for a llama-server (or another OpenAI-compatible server)."""

    def __init__(
        self,
        base_url: str,
        *,
        model_name: str = "qwen3-vl-8b",
        request_timeout: float = 300,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        if self.base_url.endswith("/v1"):
            self.base_url = self.base_url[:-3]
        self.model_name = model_name
        self.request_timeout = request_timeout

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int = 512,
        temperature: float = 0.2,
    ) -> str:
        payload = {
            "model": self.model_name,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": False,
        }
        request = Request(
            f"{self.base_url}/v1/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json; charset=utf-8"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.request_timeout) as response:
                raw = response.read()
        except HTTPError as exc:
            try:
                detail = exc.read().decode("utf-8", errors="replace")[:800]
            except Exception:
                detail = "unable to read error response"
            # Never include the request body: it can contain a base64 image.
            raise ModelError(f"Model server returned HTTP {exc.code}: {detail}") from None
        except (URLError, TimeoutError, OSError) as exc:
            raise ModelError(
                f"Model server network error ({type(exc).__name__})"
            ) from None
        try:
            result = json.loads(raw.decode("utf-8"))
            choices = result["choices"]
            content = choices[0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError, UnicodeDecodeError):
            raise ModelError("Model server returned an unexpected chat response") from None
        if isinstance(content, list):
            content = "".join(
                str(part.get("text", ""))
                for part in content
                if isinstance(part, dict)
            )
        if not isinstance(content, str) or not content.strip():
            raise ModelError("Model server returned an empty response")
        return content.strip()


class LlamaServer:
    """Start a CPU llama-server for the duration of one bot run."""

    def __init__(
        self,
        *,
        binary: str,
        model_path: str,
        mmproj_path: str,
        host: str = "127.0.0.1",
        port: int = 0,
        context_size: int = 8192,
        image_max_tokens: int = 2048,
        threads: int | None = None,
        startup_timeout: float = 600,
        request_timeout: float = 300,
        log_path: str = ".run/llama-server.log",
        model_name: str = "qwen3-vl-8b",
    ) -> None:
        self.binary = binary
        self.model_path = Path(model_path).expanduser().resolve()
        self.mmproj_path = Path(mmproj_path).expanduser().resolve()
        self.host = host
        self.port = port
        self.context_size = context_size
        self.image_max_tokens = image_max_tokens
        self.threads = threads or max(1, min(8, os.cpu_count() or 1))
        self.startup_timeout = startup_timeout
        self.request_timeout = request_timeout
        self.log_path = Path(log_path)
        self.model_name = model_name
        self.process: subprocess.Popen[bytes] | None = None
        self.client: ModelClient | None = None
        self._log_handle = None

    def _resolve_binary(self) -> Path:
        candidate = Path(self.binary).expanduser()
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate.resolve()
        # Release archives have used both a top-level binary and build/bin over
        # time.  Accept either layout without requiring a symlink.
        if candidate.parent != Path("."):
            root = candidate.parent
            for name in ("llama-server", "build/bin/llama-server", "bin/llama-server"):
                possible = root / name
                if possible.is_file() and os.access(possible, os.X_OK):
                    return possible.resolve()
        elif shutil.which(self.binary):
            return Path(shutil.which(self.binary)).resolve()
        raise ModelError(
            f"llama-server was not found at {self.binary}; run scripts/bootstrap.sh first"
        )

    def _free_port(self) -> int:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind((self.host, 0))
            return int(sock.getsockname()[1])

    def _log_tail(self) -> str:
        try:
            return self.log_path.read_text(encoding="utf-8", errors="replace")[-4000:]
        except OSError:
            return ""

    def start(self) -> "LlamaServer":
        for label, path in (("model", self.model_path), ("mmproj", self.mmproj_path)):
            if not path.is_file() or path.stat().st_size == 0:
                raise ModelError(f"{label} file is missing or empty: {path}")
        binary = self._resolve_binary()
        self.port = self.port or self._free_port()
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        command = [
            str(binary),
            "--model",
            str(self.model_path),
            "--mmproj",
            str(self.mmproj_path),
            "--no-mmproj-offload",
            "--image-max-tokens",
            str(self.image_max_tokens),
            "--host",
            self.host,
            "--port",
            str(self.port),
            "--ctx-size",
            str(self.context_size),
            "--threads",
            str(self.threads),
            "--parallel",
            "1",
        ]
        self._log_handle = self.log_path.open("ab")
        try:
            self.process = subprocess.Popen(  # noqa: S603 - path is locally configured
                command,
                stdin=subprocess.DEVNULL,
                stdout=self._log_handle,
                stderr=subprocess.STDOUT,
                cwd=str(binary.parent),
            )
        except OSError as exc:
            self._log_handle.close()
            self._log_handle = None
            raise ModelError(f"Could not start llama-server: {type(exc).__name__}") from None

        base_url = f"http://{self.host}:{self.port}"
        deadline = time.monotonic() + self.startup_timeout
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                tail = self._log_tail()
                self.stop()
                raise ModelError(
                    "llama-server exited during startup. "
                    + (f"Last log lines:\n{tail}" if tail else "See the server log.")
                )
            try:
                with urlopen(f"{base_url}/health", timeout=2) as response:
                    if response.status == 200:
                        self.client = ModelClient(
                            base_url,
                            model_name=self.model_name,
                            request_timeout=self.request_timeout,
                        )
                        return self
            except (URLError, TimeoutError, OSError):
                pass
            time.sleep(1)
        self.stop()
        tail = self._log_tail()
        raise ModelError(
            "Timed out waiting for llama-server. "
            + (f"Last log lines:\n{tail}" if tail else "See the server log.")
        )

    def __enter__(self) -> "LlamaServer":
        return self.start()

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.stop()

    def stop(self) -> None:
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5)
        self.process = None
        if self._log_handle is not None:
            self._log_handle.close()
            self._log_handle = None
