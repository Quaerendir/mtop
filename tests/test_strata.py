"""Strata backend (experimental): /v1/status + /metrics, the collector, rendering, export."""

import json
import sys
import time

import pytest

import mtop
from mtop import export, procfs, strata

URL = "http://localhost:8080"
STATUS = {
    "service": "strata", "model": "qwen4", "loaded": True, "engine": "0.1.100-metal",
    "uptime_s": 384, "concurrency": {"serving": 1, "requested": 1},
    "last_timings": {"prompt_per_second": 1641.1, "predicted_per_second": 73.8},
}
CALLER = {"client": "SECRET-client", "ip": "10.9.8.7", "ua": "SECRET-agent"}
IDLE = {"state": "idle", "queued": 0, "prompt_read": None, "caller": None, "queue": []}
READING = {"state": "reading", "queued": 2, "prompt_read": 2048, "prompt_total": 4096,
           "generated": 0, "max_tokens": 400, "elapsed_s": 1.5, "tok_s": None,
           "prefill_tok_s_mean": 1531.3, "caller": CALLER}
GENERATING = {"state": "generating", "queued": 0, "prompt_read": None, "generated": 178,
              "max_tokens": 400, "elapsed_s": 6.0, "tok_s": 78.9, "caller": CALLER}


def metrics(live=IDLE):
    return {
        "engine": {"context": 65536, "kv": "fp16", "drafting": "mtp", "images": True},
        "live": live,
        "requests": [{"id": "SECRET-id", "caller": CALLER}],
        "totals": {"requests": 7, "prompt_tokens": 22320, "reused": 0, "output_tokens": 2230,
                   "drafts_offered": 2000, "drafts_accepted": 1000},
    }


def collector(monkeypatch, replies, url=URL, mode="api"):
    c = mtop.Collector("strata", url, 1.0, show_gpu=False, mode=mode, backend="strata")
    monkeypatch.setattr(c.primary, "get_json",
                        lambda path, timeout=5: replies.get(path, (False, "HTTP 404 Not Found")))
    return c


def collect(monkeypatch, live=IDLE, status=STATUS):
    return collector(monkeypatch, {"/v1/status": (True, status),
                                   "/metrics": (True, metrics(live))}).collect(time.monotonic())


def test_collects_the_model_version_and_activity(monkeypatch):
    snap = collect(monkeypatch, GENERATING)
    assert snap["models_ok"] and snap["server"]["version"] == "0.1.100-metal"
    assert snap["models"] == [{
        "name": "qwen4", "state": "loaded", "running": True, "context_length": 65536,
        "parallel": 1, "kv": "fp16", "drafting": "mtp", "images": True}]
    act = snap["endpoints"][0]["activity"]
    assert (act["state"], act["tok_s"], act["totals"]["requests"]) == ("generating", 78.9, 7)


def test_callers_and_requests_reach_no_output(monkeypatch):
    snap = collect(monkeypatch, READING)
    for text in (json.dumps(snap, default=str), export.prometheus_text(snap, "9", now=0.0)):
        assert "SECRET" not in text and "10.9.8.7" not in text


def test_an_unloaded_model_is_not_counted(monkeypatch):
    snap = collect(monkeypatch, status={**STATUS, "loaded": False})
    assert snap["models"] == [{"name": "qwen4", "state": "unloaded", "running": False}]
    assert "mtop_models_loaded{" in (text := export.prometheus_text(snap, "9", now=0.0))
    assert next(ln for ln in text.splitlines() if ln.startswith("mtop_models_loaded{")
                ).endswith(" 0")


def test_without_metrics_the_model_still_shows(monkeypatch, win):
    snap = collector(monkeypatch, {"/v1/status": (True, STATUS)}).collect(time.monotonic())
    assert snap["models_ok"] and snap["models"][0]["context_length"] is None
    mtop.render_models(win, 0, snap)
    assert "qwen4" in win.text() and "last answer 73.8 tok/s" in win.text()


@pytest.mark.parametrize("junk", [None, [], "x", {"engine": [], "live": 3, "totals": "no"},
                                  {"engine": {"context": "64K", "images": 1},
                                   "live": {"state": "reading", "prompt_read": "a"},
                                   "totals": {"requests": None}}])
def test_a_changed_metrics_shape_never_raises(win, junk):
    status = {"service": "strata", "model": "m", "loaded": True, "concurrency": 4,
              "last_timings": []}
    ep = {"models_ok": True, "models": strata.model_rows(status, junk),
          "activity": strata.activity(status, junk)}
    snap = {"backend": "strata", "status": "api-only", "mode": "api", **ep, "endpoints": [ep]}
    mtop.render_models(win, 0, snap)
    assert " m " in win.text()
    export.prometheus_text(snap, "9", now=0.0)


def test_another_server_on_the_port_is_an_error(monkeypatch):
    c = collector(monkeypatch, {"/v1/status": (True, {"status": "ok"})})
    snap = c.collect(time.monotonic())
    assert not snap["models_ok"] and "not a Strata server" in snap["models_err"]


def test_refused_hints_at_launch_only_locally(monkeypatch):
    refused = {"/v1/status": (False, "[Errno 61] Connection refused")}
    err = collector(monkeypatch, refused).collect(time.monotonic())["models_err"]
    assert "strata launch" in err
    c = collector(monkeypatch, refused, url="http://mac:8080")
    assert "strata launch" not in c.collect(time.monotonic())["models_err"]


def test_a_remote_url_never_takes_the_local_process(monkeypatch):
    monkeypatch.setattr(mtop.collector, "find_strata_pid", lambda port: 42)
    assert not collector(monkeypatch, {}, url="http://mac:8080")._detect_local()
    assert collector(monkeypatch, {})._detect_local()


# ── process ─────────────────────────────────────────────────────────────────

SERVER = ["/x/python3", "-m", "serve.server", "--engine", "strata", "--port", "8080"]


def test_find_pid_macos_matches_the_port(monkeypatch):
    monkeypatch.setattr(procfs, "IS_DARWIN", True)
    ps = f"  10 /x/python3 -m strata_control.runtime --host\n  11 {' '.join(SERVER)}\n"
    monkeypatch.setattr(procfs, "run_cmd", lambda cmd, timeout=5: (True, ps))
    assert procfs.find_strata_pid(8080) == 11
    assert procfs.find_strata_pid() == 11
    assert procfs.find_strata_pid(9000) is None


def test_find_pid_linux(monkeypatch):
    argv = {10: ["bash"], 11: SERVER, 12: None}
    monkeypatch.setattr(procfs, "IS_DARWIN", False)
    monkeypatch.setattr(procfs.os.path, "isdir", lambda p: True)
    monkeypatch.setattr(procfs.os, "listdir", lambda p: ["10", "11", "12", "self"])
    monkeypatch.setattr(procfs, "read_proc_cmdline", argv.get)
    monkeypatch.setattr(procfs, "proc_starttime_ticks", lambda pid: pid)
    assert procfs.find_strata_pid(8080) == 11
    assert procfs.find_strata_pid(9000) is None


# ── rendering, export, CLI ──────────────────────────────────────────────────

def test_screen_reading_generating_idle(monkeypatch):
    def first(live):
        act = collect(monkeypatch, live)["endpoints"][0]["activity"]
        return mtop.strata_activity_lines(act)
    (line, kind), (totals, _) = first(READING)
    assert kind == "warn" and "2048/4096  50%" in line and "2 queued" in line
    assert totals.startswith("since start (6m 24s): 7 requests") and "drafts accepted 50%" in totals
    line, kind = first(GENERATING)[0]
    assert kind == "ok" and "178/400 tokens · 78.9 tok/s" in line
    line, kind = first(IDLE)[0]
    assert kind == "dim" and "last answer 73.8 tok/s" in line


def test_no_server_config_section(win):
    assert mtop.render_server_config(win, 0, {"backend": "strata", "mode": "local"}) == 0


def test_prometheus(monkeypatch):
    text = export.prometheus_text(collect(monkeypatch, READING), "9", now=0.0)
    got = {ln.split("{")[0]: ln.rsplit(" ", 1)[1] for ln in text.splitlines()
           if ln.startswith("mtop_strata")}
    assert got["mtop_strata_requests_total"] == "7"
    assert got["mtop_strata_prompt_progress_ratio"] == "0.5"
    assert got["mtop_strata_generation_tokens_per_second"] == "0"
    assert got["mtop_strata_queued_requests"] == "2"
    assert "# TYPE mtop_strata_requests_total counter" in text


def test_control_is_refused(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["mtop", "--backend", "strata", "--control"])
    with pytest.raises(SystemExit):
        mtop.main()
    assert "experimental" in capsys.readouterr().err


def test_api_key_goes_out_as_bearer(monkeypatch):
    seen = []
    monkeypatch.setenv("STRATA_API_KEY", "k1")
    monkeypatch.setenv("OLLAMA_API_KEY", "other")
    monkeypatch.setattr(sys, "argv", ["mtop", "--backend", "strata", "--json"])
    monkeypatch.setattr(mtop.cli, "headless_main", lambda args: seen.append(args) or 0)
    with pytest.raises(SystemExit):
        mtop.main()
    ep = seen[0].endpoints[0]
    assert ep.url == URL and "k1" in str(vars(ep)) and "other" not in str(vars(ep))
