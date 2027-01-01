"""
mtop.strata — reading a Strata server (github.com/Niko1221/Strata). EXPERIMENTAL.

Two calls: `GET /v1/status` (is a model loaded, how many requests it serves at
once, the speed of the last answer) and `GET /metrics` (the engine's settings,
the request in progress, totals since the start).

Strata is young and its API still moves, so every field here is optional: a
missing one, or one of another type, is None and never an error. /metrics also
describes the callers and the recent requests one by one; only numbers and the
state words are taken over, so none of that reaches the screen or an export.
"""

from __future__ import annotations

from typing import Any

STATUS_PATH = "/v1/status"
METRICS_PATH = "/metrics"

TOTALS = ("requests", "prompt_tokens", "reused", "output_tokens",
          "drafts_offered", "drafts_accepted")


def _dict(v: Any) -> dict:
    return v if isinstance(v, dict) else {}


def _num(v: Any) -> int | float | None:
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def _text(v: Any) -> str | None:
    return v if isinstance(v, str) and v else None


def is_status(data: Any) -> bool:
    """Whether `data` is a Strata server's /v1/status reply."""
    return isinstance(data, dict) and data.get("service") == "strata"


def model_rows(status: dict, metrics: Any) -> list[dict]:
    """The one model a Strata server is set up for, loaded or not."""
    name = _text(status.get("model"))
    if name is None:
        return []
    engine = _dict(_dict(metrics).get("engine"))
    loaded = status.get("loaded") is True
    row: dict = {"name": name, "state": "loaded" if loaded else "unloaded", "running": loaded}
    if loaded:
        row.update(
            context_length=_num(engine.get("context")) or _num(engine.get("max_context")),
            parallel=_num(_dict(status.get("concurrency")).get("serving")),
            kv=_text(engine.get("kv")),
            drafting=_text(engine.get("drafting")),
            images=engine["images"] if isinstance(engine.get("images"), bool) else None)
    return [row]


def activity(status: dict, metrics: Any) -> dict:
    """What the server is doing, how fast it last answered, and its totals."""
    metrics = _dict(metrics)
    live, totals = _dict(metrics.get("live")), _dict(metrics.get("totals"))
    last = _dict(status.get("last_timings"))
    return {
        "state": _text(live.get("state")),
        "queued": _num(live.get("queued")),
        "prompt_read": _num(live.get("prompt_read")),
        "prompt_total": _num(live.get("prompt_total")),
        "generated": _num(live.get("generated")),
        "max_tokens": _num(live.get("max_tokens")),
        "elapsed": _num(live.get("elapsed_s")),
        "tok_s": _num(live.get("tok_s")),
        "prefill_tok_s": _num(live.get("prefill_tok_s_mean")),
        "last_tok_s": _num(last.get("predicted_per_second")),
        "last_prefill_tok_s": _num(last.get("prompt_per_second")),
        "uptime_sec": _num(status.get("uptime_s")),
        "totals": {k: _num(totals.get(k)) for k in TOTALS},
    }
