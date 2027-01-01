"""Persistent polling offset for scheduled GitHub Actions runs."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class StateError(RuntimeError):
    pass


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


class StateStore:
    """A tiny atomic JSON store; no database or external service is needed."""

    def __init__(self, path: str) -> None:
        self.path = Path(path)
        self.data: dict[str, Any] = {"offset": None, "last_run": None}
        if self.path.exists():
            try:
                loaded = json.loads(self.path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise StateError(f"Cannot read state file {self.path}: {type(exc).__name__}") from None
            if not isinstance(loaded, dict):
                raise StateError("State file must contain a JSON object")
            offset = loaded.get("offset")
            if offset is not None and (
                isinstance(offset, bool) or not isinstance(offset, int) or offset < 0
            ):
                raise StateError("State offset must be a non-negative integer or null")
            self.data = {"offset": offset, "last_run": loaded.get("last_run")}

    @property
    def offset(self) -> int | None:
        return self.data["offset"]

    def _write(self) -> None:
        temporary = self.path.with_name(f".{self.path.name}.tmp")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with temporary.open("w", encoding="utf-8") as handle:
                json.dump(self.data, handle, ensure_ascii=False, indent=2)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, self.path)
        except OSError as exc:
            raise StateError(f"Cannot write state file {self.path}: {type(exc).__name__}") from None
        finally:
            try:
                temporary.unlink()
            except OSError:
                pass

    def touch(self) -> None:
        """Record a run even when there are no messages (also keeps CI active)."""
        self.data["last_run"] = utc_now()
        self._write()

    def save_offset(self, offset: int | None) -> None:
        if offset is not None and (
            isinstance(offset, bool) or not isinstance(offset, int) or offset < 0
        ):
            raise StateError("Offset must be a non-negative integer or null")
        self.data["offset"] = offset
        self._write()
