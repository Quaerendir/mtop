"""
mtop.lmstudio — reading LM Studio's REST API (v1) and its server log.

`GET /api/v1/models` is the one call needed: every downloaded model, each with
its loaded instances and the config they were loaded with. LM Studio answers
a path it does not know with HTTP 200 and `{"error": ...}`, so a server too
old for the v1 API has to be told apart by the body, not by the status.
"""

from __future__ import annotations

import glob
import os
from typing import Any

from .logs import FileLogs

MODELS_PATH = "/api/v1/models"
LOAD_PATH = "/api/v1/models/load"
UNLOAD_PATH = "/api/v1/models/unload"
LOG_GLOB = os.path.join("~", ".lmstudio", "server-logs", "*", "*.log")
# The two lines LM Studio logs for each of mtop's own polls.
POLL_LINES = (f"Received request: GET to {MODELS_PATH}", "models from v1 API")


def reply_error(data: Any) -> str | None:
    """The message of an `{"error": ...}` body (a string or an object)."""
    err = data.get("error") if isinstance(data, dict) else None
    if not err:
        return None
    return str(err.get("message") or err) if isinstance(err, dict) else str(err)


def model_rows(data: Any) -> list[dict] | None:
    """One row per loaded instance, then one per model that is not loaded;
    None when `data` is not a /api/v1/models reply.

    `name` is the instance id for a loaded model (what a request names, and
    what unload takes) and the model key otherwise. `key` is always the latter.
    """
    models = data.get("models") if isinstance(data, dict) else None
    if not isinstance(models, list):
        return None
    loaded: list[dict] = []
    idle: list[dict] = []
    for m in models:
        if not isinstance(m, dict):
            continue
        key = m.get("key") or "?"
        base = {
            "name": key,
            "key": key,
            "kind": m.get("type") or "",
            "size": m.get("size_bytes"),
            "params": m.get("params_string"),
            "format": m.get("format"),
            "max_context_length": m.get("max_context_length"),
            "details": {"family": m.get("architecture"),
                        "quantization_level": (m.get("quantization") or {}).get("name")},
            "state": "unloaded",
            "running": False,
        }
        instances = m.get("loaded_instances") or []
        for inst in instances:
            config = inst.get("config") or {}
            loaded.append({**base, "name": inst.get("id") or key, "state": "loaded",
                           "running": True, "engine": inst.get("engine"),
                           "context_length": config.get("context_length"),
                           "parallel": config.get("parallel")})
        if not instances:
            idle.append(base)
    return loaded + idle


class LmStudioLogs(FileLogs):
    """The newest file under ~/.lmstudio/server-logs, without mtop's own polls.

    LM Studio starts a new file per day (and past a size), so the newest one
    is looked up on every read; FileLogs starts over when the inode changes.
    """

    def __init__(self, pattern: str = LOG_GLOB):
        super().__init__("")
        self.name = "LM Studio server log"
        self.pattern = os.path.expanduser(pattern)

    def tail(self, n: int):
        try:
            self.path = max(glob.glob(self.pattern), key=os.path.getmtime)
        except (OSError, ValueError):
            return False, f"no log file matches {self.pattern}"
        ok, res = super().tail(self._lines.maxlen or n)
        if not ok:
            return ok, res
        return True, [ln for ln in res if not any(p in ln[1] for p in POLL_LINES)][-n:]
