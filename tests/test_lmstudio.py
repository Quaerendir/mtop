"""LM Studio backend: /api/v1/models rows, the collector, rendering, --control, logs."""

import os
import time

import pytest

import mtop
from mtop import export, lmstudio, procfs

URL = "http://localhost:1234"
MUSE = {
    "type": "llm", "key": "muse", "architecture": "muse_glimmer", "format": "mlx",
    "quantization": {"name": "4bit", "bits_per_weight": 4}, "size_bytes": 17404952403,
    "params_string": "30B", "max_context_length": 1048576,
    "loaded_instances": [{"id": "muse", "engine": "mlx-llm",
                          "config": {"context_length": 64000, "parallel": 1}}],
}
NOMIC = {"type": "embedding", "key": "nomic", "quantization": None, "size_bytes": 84000000,
         "params_string": None, "loaded_instances": [], "max_context_length": 2048,
         "format": "gguf"}
REPLY = {"models": [NOMIC, MUSE]}


def collector(monkeypatch, reply, url=URL, mode="api"):
    c = mtop.Collector("lm-studio", url, 1.0, show_gpu=False, mode=mode, backend="lm-studio")
    asked = []

    def get_json(path, timeout=5):
        asked.append(path)
        return reply
    monkeypatch.setattr(c.primary, "get_json", get_json)
    return c, asked


def test_rows_put_loaded_instances_first():
    rows = lmstudio.model_rows(REPLY)
    assert [(r["name"], r["state"], r["running"]) for r in rows] == [
        ("muse", "loaded", True), ("nomic", "unloaded", False)]
    assert rows[0]["context_length"] == 64000
    assert rows[0]["details"] == {"family": "muse_glimmer", "quantization_level": "4bit"}


def test_each_loaded_instance_is_a_row_with_its_own_id():
    two = {**MUSE, "loaded_instances": [{"id": "muse"}, {"id": "muse:2"}]}
    rows = lmstudio.model_rows({"models": [two]})
    assert [(r["name"], r["key"]) for r in rows] == [("muse", "muse"), ("muse:2", "muse")]


@pytest.mark.parametrize("data", [None, [], {}, {"error": "Unexpected endpoint"}])
def test_rows_none_for_another_reply(data):
    assert lmstudio.model_rows(data) is None


def test_reply_error_reads_both_shapes():
    assert lmstudio.reply_error({"error": "nope"}) == "nope"
    assert lmstudio.reply_error({"error": {"type": "x", "message": "gone"}}) == "gone"
    assert lmstudio.reply_error({"instance_id": "a"}) is None


def test_collect_asks_only_for_the_models(monkeypatch):
    # LM Studio logs an ERROR for a path it does not know, /api/version included.
    c, asked = collector(monkeypatch, (True, REPLY))
    snap = c.collect(time.monotonic())
    assert snap["models_ok"] and len(snap["models"]) == 2
    assert set(asked) == {"/api/v1/models"}


def test_an_error_body_with_http_200_is_not_ok(monkeypatch):
    c, _ = collector(monkeypatch, (True, {"error": "Unexpected endpoint or method."}))
    snap = c.collect(time.monotonic())
    assert not snap["models_ok"]
    assert "0.4+" in snap["models_err"] and "Unexpected endpoint" in snap["models_err"]


def test_refused_hints_at_the_server_switch_only_locally(monkeypatch):
    refused = (False, "[Errno 61] Connection refused")
    c, _ = collector(monkeypatch, refused)
    assert "lms server start" in c.collect(time.monotonic())["models_err"]
    c, _ = collector(monkeypatch, refused, url="http://mac:1234")
    assert "lms" not in c.collect(time.monotonic())["models_err"]


def test_a_remote_url_never_takes_the_local_process(monkeypatch):
    monkeypatch.setattr(mtop.collector, "find_lm_studio_pid", lambda: 42)
    c, _ = collector(monkeypatch, (True, REPLY), url="http://mac:1234")
    assert not c._detect_local()
    c, _ = collector(monkeypatch, (True, REPLY))
    assert c._detect_local()


def test_find_pid_macos_falls_back_to_llmster(monkeypatch):
    monkeypatch.setattr(procfs, "IS_DARWIN", True)
    monkeypatch.setattr(procfs, "run_cmd", lambda cmd, timeout=5: (
        (True, "77\n") if cmd[-1] == "llmster" else (False, "")))
    assert procfs.find_lm_studio_pid() == 77


def test_find_pid_linux_skips_electron_helpers(monkeypatch):
    argv = {10: ["/opt/lm-studio", "--type=renderer"], 11: ["/opt/lm-studio"], 12: ["bash"]}
    monkeypatch.setattr(procfs, "IS_DARWIN", False)
    monkeypatch.setattr(procfs.os.path, "isdir", lambda p: True)
    monkeypatch.setattr(procfs.os, "listdir", lambda p: ["10", "11", "12", "self"])
    monkeypatch.setattr(procfs, "read_proc_cmdline", argv.get)
    monkeypatch.setattr(procfs, "proc_starttime_ticks", lambda pid: pid)
    assert procfs.find_lm_studio_pid() == 11


# ── rendering, export ───────────────────────────────────────────────────────

def snapshot(models=None):
    return {"backend": "lm-studio", "status": "running", "mode": "local", "models_ok": True,
            "models": lmstudio.model_rows(REPLY) if models is None else models}


def test_table_shows_loaded_context_and_unloaded_models(win):
    mtop.render_models(win, 0, snapshot())
    line = {name: next(ln for ln in win.text().splitlines() if name in ln)
            for name in ("muse", "nomic")}
    assert "loaded" in line["muse"] and "64000" in line["muse"] and "16.21 G" in line["muse"]
    assert "unloaded" in line["nomic"] and "gguf" in line["nomic"]


def test_no_server_config_section(win):
    assert mtop.render_server_config(win, 0, snapshot()) == 0


def test_prometheus_counts_only_loaded_models():
    text = export.prometheus_text(snapshot(), "9.9.9", now=0.0)
    assert 'backend="lm-studio"' in text
    assert "mtop_models_loaded" in text and 'model="nomic"' not in text
    assert 'model="muse"' in text


# ── --control ───────────────────────────────────────────────────────────────

class FakeEndpoint:
    label = "lm"

    def __init__(self, reply=(True, {})):
        self.reply, self.posts = reply, []

    def post_json(self, path, body, timeout=5, parse=True):
        self.posts.append((path, body))
        return self.reply


def control(ep, models=None, select="muse"):
    mc = mtop.ModelControl([ep], "lm-studio")
    mc.sync(snapshot(models))
    mc.selected = (0, select)
    return mc


def settle(mc):
    deadline = time.monotonic() + 5
    while mc.busy and time.monotonic() < deadline:
        time.sleep(0.005)
    assert not mc.busy


def test_stop_unloads_the_instance_after_yes():
    ep = FakeEndpoint()
    mc = control(ep)
    mc.request_stop()
    assert mc.confirm == (0, "muse") and not ep.posts
    mc.answer(True)
    settle(mc)
    assert ep.posts == [("/api/v1/models/unload", {"instance_id": "muse"})]


def test_stop_refuses_an_unloaded_model():
    ep = FakeEndpoint()
    mc = control(ep, select="nomic")
    mc.request_stop()
    assert mc.confirm is None and "not running" in mc.notice(time.monotonic())[0]


def test_load_next_to_another_model_asks_first():
    ep = FakeEndpoint()
    mc = control(ep, select="nomic")
    mc.request_load()
    text, kind = mc.notice(time.monotonic())
    assert kind == "ask" and "fit in memory next to muse" in text and not ep.posts
    mc.answer(True)
    settle(mc)
    assert ep.posts == [("/api/v1/models/load", {"model": "nomic"})]


def test_load_with_nothing_loaded_starts_at_once():
    ep = FakeEndpoint()
    mc = control(ep, lmstudio.model_rows({"models": [NOMIC]}), select="nomic")
    mc.request_load()
    settle(mc)
    assert ep.posts == [("/api/v1/models/load", {"model": "nomic"})]


def test_an_error_body_fails_the_action():
    ep = FakeEndpoint((True, {"error": "Unexpected endpoint"}))
    mc = control(ep)
    mc.request_stop()
    mc.answer(True)
    settle(mc)
    text, kind = mc.notice(time.monotonic())
    assert kind == "err" and "Unexpected endpoint" in text


def test_keep_and_pull_only_explain():
    mc = control(FakeEndpoint())
    mc.request_ttl()
    assert mc.ttl_target is None and "TTL" in mc.notice(time.monotonic())[0]
    mc.request_pull()
    assert mc.pull_prompt is None and "lms get" in mc.notice(time.monotonic())[0]


# ── logs ────────────────────────────────────────────────────────────────────

def test_logs_follow_the_newest_file_without_own_polls(tmp_path):
    for i, name in enumerate(("2026-11/a.log", "2026-12/b.log")):
        p = tmp_path / name
        p.parent.mkdir()
        p.write_text(f"[DEBUG] Received request: GET to /api/v1/models\n"
                     f"[INFO] Returning 8 models from v1 API\n[INFO] line {name}\n")
        os.utime(p, (1000 + i, 1000 + i))
    src = lmstudio.LmStudioLogs(str(tmp_path / "*" / "*.log"))
    ok, lines = src.tail(5)
    assert ok and [t for _, t in lines] == ["[INFO] line 2026-12/b.log"]
    newer = tmp_path / "2026-12" / "c.log"
    newer.write_text("[INFO] next day\n")
    assert [t for _, t in src.tail(5)[1]] == ["[INFO] next day"]


def test_logs_without_a_file(tmp_path):
    ok, why = lmstudio.LmStudioLogs(str(tmp_path / "*.log")).tail(5)
    assert not ok and "no log file" in why
