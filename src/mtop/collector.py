"""
mtop.collector — the background thread that gathers everything and publishes
immutable snapshots.

All blocking I/O (subprocess, HTTP with up to 5 s timeouts, Engine API
sockets) lives here so the curses loop only ever draws the latest dict.
"""

from __future__ import annotations

import concurrent.futures
import os
import threading
import time
from collections import deque
from datetime import datetime, timedelta, timezone
from typing import Any

from .comfyui import (HISTORY_ITEMS, NON_MODEL_FOLDERS, catalog_counts, last_job,
                      models_in_use, node_class, queue_summary, queued_by_client)
from .comfywatch import ComfyProgress
from .container import ContainerRuntime, detect_runtime
from .export import parse_iso, parse_size
from .gpu import (AmdSysfsProvider, AppleGpuProvider, GpuMonitor, GpuProvider,
                  IntelSysfsProvider, NvidiaSmiProvider, NvmlProvider, RocmSmiProvider,
                  TegraUnifiedProvider)
from .lmstudio import MODELS_PATH, LmStudioLogs, model_rows, reply_error
from .logs import (ContainerLogs, FileLogs, JournalLogs, LogSource, line_level, request_stats,
                   strip_ansi)
from .procfs import (find_comfyui_pid, find_llama_swap_pid, find_lm_studio_pid, find_ollama_pid,
                     find_strata_pid, host_cpu_count, proc_children_map,
                     process_tree, proc_uptime_sec, read_acpi_thermal, read_proc_cmdline,
                     read_proc_cpu_ticks, read_proc_environ, read_proc_ppid, read_proc_pss_bytes,
                     read_proc_rss_bytes, read_unified_memory, systemd_environment,
                     systemd_llama_swap, systemd_ollama, systemd_output_file, total_ram_bytes)
from .runner import (inference_env, link_runners_to_gpus, match_runners_to_models,
                     match_vllm_runners_to_models, parse_generic_argv, parse_runner_argv,
                     parse_sglang_argv, parse_vllm_argv)
from .strata import METRICS_PATH, STATUS_PATH, is_status
from .strata import activity as strata_activity
from .strata import model_rows as strata_rows
from .swapwatch import SwapActivity
from .util import (CLK_TCK, IS_DARWIN, IS_LINUX, Endpoint, api_port, fmt_duration,
                   is_loopback_url, relative_time, run_cmd, to_float)

SLOW_FLOOR = 2.0          # minimum cadence for docker stats / nvidia-smi
STALE_FACTOR = 3.0        # snapshot older than interval*factor => flagged stale
JSON_CPU_WINDOW = 0.5     # --json: seconds between the two /proc CPU samples
HISTORY_LEN = 240         # sparkline samples kept (one per slow cycle, >= 2 s each)
LOG_FETCH = 200           # log lines fetched per slow cycle (request stats window)
DEFAULT_LOG_LINES = 8     # log lines shown on screen
EXTRA_WAIT = 1.0          # seconds a non-primary endpoint may hold up a cycle
CATALOG_TTL = 60.0        # ComfyUI: seconds between re-reads of the /models folders


class Collector(threading.Thread):
    """Gathers container/GPU/API data in the background.

    Publishes point-in-time snapshot dicts; the UI thread reads the latest
    one under a lock. All blocking I/O (subprocess, HTTP with up to 5 s
    timeouts) lives here so the curses loop stays responsive.

    ``interval`` and ``show_raw_ps`` are mutated from the UI thread; both
    are single-reference reads/writes so the GIL makes them safe without
    additional locking.

    ``mode`` selects the data source:
      docker — inspect/stats/exec a container, through the Engine API on a
               socket when one answers, else the docker/podman CLI
      local  — monitor a bare-metal `ollama serve` process (systemd/proc/ps)
      api    — API only, no host resource stats (former --no-docker)
      auto   — probe docker first, then a local process, else api; the
               resolved mode is cached once a concrete source is found

    ``backend`` selects the API dialect and, in ``local`` mode, which process
    to look for:
      ollama     — /api/ps + /api/version, systemd unit `ollama.service`,
                   runner argv parsed as llama.cpp/Ollama flags
      llama-swap — /v1/models + /running (no /api/version — llama-swap has
                   none), systemd **user** unit `llama-swap.service`, runner
                   argv parsed as `vllm serve` flags. Model matching is an
                   exact id join (llama-swap's config key is the same string
                   on both the catalog and the runner's --served-model-name),
                   not Ollama's context-length heuristic.
      comfyui    — /queue + /history (models of the running and recent jobs,
                   see mtop.comfyui) and the /models catalog, version from
                   /system_stats, no systemd unit (a `python main.py` from a
                   ComfyUI checkout), no runner processes: ComfyUI runs the
                   models in its own process.
      lm-studio  — /api/v1/models (downloaded models and their loaded
                   instances), no version call. The process is the desktop
                   app or the headless `llmster`; the model workers are its
                   children, but their argv does not say which model they run.
    """

    def __init__(self, container: str, api_url: str, interval: float,
                 show_gpu: bool, mode: str = "auto", show_raw_ps: bool = False,
                 show_runners: bool = True, runtime: str = "auto",
                 container_runtime: ContainerRuntime | None = None,
                 show_env: bool = True, endpoints: list[Endpoint] | None = None,
                 show_logs: bool = False, log_lines: int = DEFAULT_LOG_LINES,
                 backend: str = "ollama"):
        super().__init__(daemon=True, name="mtop-collector")
        self.backend = backend              # ollama | llama-swap | comfyui | lm-studio
        self.show_env = show_env
        self.show_logs = show_logs
        self.log_lines = log_lines
        self._log_source: LogSource | None = None
        self._log_mode: str | None = None       # mode the source was built for
        self._logs: dict | None = None
        # Sparkline history, one sample per slow cycle. Keys: "cpu", "mem",
        # and "gpu:<vendor>:<index>:<util|mem>".
        self._history: dict[str, deque] = {}
        self.container = container
        self.runtime_pref = runtime         # auto | api | cli
        self._runtime: ContainerRuntime | None = container_runtime
        self._runtime_probed = container_runtime is not None
        # The first endpoint is the *primary*: it is the one the docker/local
        # source, the runner match and the raw `ollama ps` refer to. Any
        # further endpoints are API-only — models and version, nothing about
        # the host they run on.
        self.endpoints = endpoints or [Endpoint(api_url)]
        self.primary = self.endpoints[0]
        self.api_url = self.primary.url
        self._versions: dict[str, str | None] = {}
        self._no_version: set[str] = set()   # endpoints whose /api/version 404s
        # In-flight /api/ps and /api/version futures per endpoint label, and
        # the last answer each extra endpoint gave. A dead remote must not
        # hold the primary's cycle hostage: extras get EXTRA_WAIT, then the
        # cycle carries their previous result forward marked `pending`.
        self._ps_pending: dict[str, concurrent.futures.Future] = {}
        self._ver_pending: dict[str, concurrent.futures.Future] = {}
        self._ps_last: dict[str, dict] = {}
        # ComfyUI /models catalog per endpoint label: (monotonic read, counts).
        self._catalog: dict[str, tuple[float, dict]] = {}
        # Used to pick the right `ollama serve` when several are running, and
        # only meaningful for a loopback URL — a remote API can't be a local pid.
        self.api_port = api_port(self.api_url) if is_loopback_url(self.api_url) else None
        self.interval = interval
        self.show_gpu = show_gpu
        self.mode = mode                    # requested: auto|docker|local|api
        self._resolved: str | None = None   # concrete mode once known
        self.show_raw_ps = show_raw_ps
        self.show_runners = show_runners

        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._wake = threading.Event()      # refresh(): collect now, not after the interval
        self._snapshot: dict = {"ts": 0.0, "status": "starting", "uptime": ""}

        # Slow-path caches (container/process stats + nvidia-smi), refreshed at
        # max(SLOW_FLOOR, self.interval) — recomputed each cycle so runtime
        # +/- interval changes take effect (fixes v0.1.0 frozen-cap bug).
        self._slow_ts: float = 0.0
        self._res_stats: dict | None = None
        self._runners: list[dict] | None = None
        self._gpu_cache: list[dict] | None = None
        self._acpi_cache: dict | None = None
        self._last_inspect: dict | None = None
        self._uptime_sec: float | None = None     # numeric twin of snap["uptime"]
        # Slow-path too: the version never changes and the environment only
        # changes with a restart.
        self._server: dict = {"version": None, "env": {}, "env_source": None}
        self._pool = (concurrent.futures.ThreadPoolExecutor(
            max_workers=len(self.endpoints), thread_name_prefix="mtop-api")
            if len(self.endpoints) > 1 else None)

        # llama-swap /api/events followers (the TTL countdown) or ComfyUI /ws
        # followers (job progress), one per endpoint. Only long-running modes
        # start them (watch_activity).
        self._activity: dict[str, SwapActivity | ComfyProgress] = {}
        # ComfyUI: (prompt_id, monotonic) the running job was first seen in
        # /queue, per endpoint — its elapsed time when /ws saw no start.
        self._job_seen: dict[str, tuple[str, float, bool]] = {}
        # Endpoints whose /queue answered before: a job first seen running
        # there started within one cycle, so that time is its start.
        self._queue_polled: set[str] = set()

        # Multi-vendor GPU registry, built lazily so `use_docker` is already
        # resolved when the nvidia provider asks for its argv prefixes.
        self._gpu_monitor: GpuMonitor | None = None

        # Previous CPU sample for the local process tree: (root_pid,
        # {pid: ticks}, monotonic). Keyed by root pid so a server restart
        # resets the baseline, and per-pid inside so a runner spawning or
        # exiting does not register as a CPU spike.
        self._cpu_prev: tuple[int, dict[int, int], float] | None = None

    @property
    def runtime(self) -> ContainerRuntime | None:
        """The container runtime, resolved on first use; None when the host has
        neither an Engine API socket nor a docker/podman CLI."""
        if not self._runtime_probed:
            self._runtime = detect_runtime(run_cmd, self.runtime_pref)
            self._runtime_probed = True
        return self._runtime

    @property
    def use_docker(self) -> bool:
        """True once auto/explicit resolution has settled on the docker source.

        Gates the container-exec GPU probe path in _gpu_read().
        """
        return self._resolved == "docker"

    # -- lifecycle -------------------------------------------------------------

    def run(self):
        self.watch_activity()
        while not self._stop.is_set():
            t0 = time.monotonic()
            snap = self.collect(t0)
            with self._lock:
                self._snapshot = snap
            elapsed = time.monotonic() - t0
            self._wake.wait(max(0.05, self.interval - elapsed))
            self._wake.clear()

    def refresh(self) -> None:
        """Collect again right away (after a model action changed the server).
        A pass already running finishes first, then the next one starts."""
        self._wake.set()

    def stop(self):
        self._stop.set()
        self._wake.set()
        self.close()

    def watch_activity(self) -> None:
        """Follow each llama-swap endpoint's event stream, so a loaded model's
        TTL counts down, or each ComfyUI endpoint's websocket, for the running
        job's progress. A one-shot snapshot has nothing to follow."""
        if self.backend not in ("llama-swap", "comfyui") or self._activity:
            return
        watcher = SwapActivity if self.backend == "llama-swap" else ComfyProgress
        for ep in self.endpoints:
            self._activity[ep.label] = w = watcher(ep)
            w.start()

    def close(self) -> None:
        """Release the endpoint thread pool (one-shot modes call this on exit,
        so a hung remote does not delay process exit by its timeout)."""
        for w in self._activity.values():
            w.stop()
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)
            self._pool = None

    def snapshot(self) -> dict:
        with self._lock:
            return self._snapshot

    # -- collection ------------------------------------------------------------

    def _resolve_mode(self) -> str:
        """Pick a concrete data source. Docker wins over a bare-metal process
        because a containerized `ollama serve` is also visible in host /proc;
        probing Docker first avoids mistaking the container for a local install.
        """
        if self.mode != "auto":
            return self.mode
        if self._detect_docker():
            return "docker"
        if self._detect_local():
            return "local"
        return "api"

    def _detect_docker(self) -> bool:
        rt = self.runtime
        if rt is None:
            return False
        info = rt.inspect(self.container)
        return bool(info) and info["status"] == "running"

    def needs_second_sample(self, snap: dict) -> bool:
        """True when CPU% in this snapshot is a delta we have no baseline for.

        local mode always; docker mode when the Engine API is in use (one-shot
        stats carry no precpu). The CLI path samples internally.
        """
        if not snap.get("pid"):
            return False
        if snap.get("mode") == "local":
            return True
        return snap.get("mode") == "docker" and str(snap.get("runtime", "")).endswith("-api")

    def _parse_argv(self, args: list[str]) -> dict | None:
        """Runner-argv parser for the active backend (see class docstring).

        llama-swap runs whatever its config says: `vllm serve`, SGLang's
        `sglang.launch_server`, or a plain `llama-server` (GGUF models),
        often side by side in one config.
        """
        if self.backend == "llama-swap":
            return (parse_vllm_argv(args) or parse_sglang_argv(args)
                    or parse_runner_argv(args))
        if self.backend in ("comfyui", "lm-studio", "strata"):
            return None
        return parse_runner_argv(args)

    def _detect_local(self) -> bool:
        if self.backend == "comfyui":
            return find_comfyui_pid(self.api_port) is not None
        if self.backend == "lm-studio":
            return self._find_lm_studio() is not None
        if self.backend == "strata":
            return self._find_strata() is not None
        if self.backend == "llama-swap":
            if IS_LINUX and systemd_llama_swap() is not None:
                return True
            return find_llama_swap_pid(self.api_port) is not None
        if IS_LINUX and systemd_ollama() is not None:
            return True
        return find_ollama_pid(self.api_port) is not None

    def _find_lm_studio(self) -> int | None:
        """The local LM Studio; none for a remote `-u` (api_port is None),
        whose host stats would be this machine's."""
        return find_lm_studio_pid() if self.api_port is not None else None

    def _find_strata(self) -> int | None:
        """The local Strata server; none for a remote `-u`, as above."""
        return find_strata_pid(self.api_port) if self.api_port is not None else None

    def force_slow(self) -> None:
        """Make the next collect() refresh the slow-path caches."""
        self._slow_ts = 0.0

    def collect(self, now: float) -> dict:
        """One full collection pass. Also used synchronously by --json."""
        # Resolve the source. Once locked to docker/local we stop probing;
        # while still on the soft 'api' fallback we keep trying to upgrade,
        # so starting mtop before Ollama is up still self-heals.
        if self.mode == "auto":
            if self._resolved in (None, "api"):
                self._resolved = self._resolve_mode()
        elif self._resolved is None:
            self._resolved = self.mode
        mode = self._resolved

        snap: dict = {
            "ts": time.monotonic(),
            "wallclock": datetime.now().astimezone().isoformat(timespec="seconds"),
            "container": self.container,
            "api_url": self.api_url,
            "mode": mode,
            "backend": self.backend,
        }
        if mode == "docker":
            snap["runtime"] = self.runtime.name if self.runtime else None

        if mode == "docker":
            status, uptime, cpu_limit, init_pid = self._inspect_container()
            snap.update(status=status, uptime=uptime, cpu_limit=cpu_limit,
                        pid=init_pid, uptime_sec=self._uptime_sec)
            if status != "running":
                # container down: no stats/runners, but the API may still
                # answer (a -u pointing elsewhere, or a restart race) and the
                # --json document keeps the same keys either way.
                snap["cpu_limit"] = None
                snap["pid"] = None
                self._res_stats = None
                self._runners = None
        elif mode == "local":
            status, pid, uptime, cpu_limit = self._local_status()
            snap.update(status=status, uptime=uptime,
                        cpu_limit=cpu_limit or host_cpu_count(), pid=pid,
                        uptime_sec=self._uptime_sec)
            if status != "running":
                # process gone but API might still answer (remote -u, race) —
                # fall through so models still render
                snap["cpu_limit"] = None
        else:  # api
            snap.update(status="api-only", uptime="", cpu_limit=None, pid=None)

        source_up = snap.get("status") == "running"
        slow_due = now - self._slow_ts >= max(SLOW_FLOOR, self.interval)
        if slow_due:
            if mode == "docker" and source_up:
                self._res_stats = self._docker_stats_read()
            elif mode == "local" and snap.get("pid"):
                self._res_stats = self._local_stats(snap["pid"])
            elif mode == "api":
                self._res_stats = None
            if self.show_gpu:
                self._gpu_cache = self._gpu_read()
                self._acpi_cache = read_acpi_thermal() if IS_LINUX else None
            self._server = self._server_info(mode, snap.get("pid"))
            self._logs = self._read_logs(mode) if self.show_logs else None
            self._slow_ts = now

        if slow_due and mode == "docker" and source_up and self.backend != "comfyui":
            self._runners = self._docker_runners(snap.get("pid"))

        snap["res_stats"] = self._res_stats if mode != "api" else None
        snap["runners"] = (self._runners if mode == "docker"
                           else (self._res_stats or {}).get("runners"))
        snap["gpus"] = self._gpu_cache if self.show_gpu else None
        snap["acpi_thermal"] = self._acpi_cache if self.show_gpu else None
        snap["server"] = self._server
        if slow_due:
            self._record_history(snap)
        snap["history"] = {k: list(v) for k, v in self._history.items()}
        if self.show_logs:
            snap["logs"] = self._logs

        results = self._fetch_models()
        primary = results[0]
        snap["models_ok"] = primary["models_ok"]
        snap["models"] = primary["models"]
        snap["models_err"] = primary["models_err"]
        snap["endpoints"] = results
        if snap.get("runners") and snap["models"]:
            if self.backend == "llama-swap":
                match_vllm_runners_to_models(snap["runners"], snap["models"])
            else:
                match_runners_to_models(snap["runners"], snap["models"])
        # Ancestry walks read the host /proc, so they only make sense when
        # the runner PIDs are host PIDs too (not the in-container exec path).
        host_pids = IS_LINUX and not any(r.get("pid_ns") == "container"
                                         for r in snap.get("runners") or [])
        link_runners_to_gpus(snap.get("runners"), snap.get("gpus"),
                             read_proc_ppid if host_pids else None)
        if self.backend == "comfyui":
            primary["gpu_mem_mib"] = self._server_gpu_mib(snap.get("pid"), snap.get("gpus"))

        if self.show_raw_ps and mode in ("docker", "local") and self.backend == "ollama":
            if mode == "docker" and self.runtime is not None:
                ok2, out2 = self.runtime.exec(self.container, ["ollama", "ps"])
            elif mode == "docker":
                ok2, out2 = False, "no container runtime"
            else:
                # The CLI reads $OLLAMA_HOST; without this a `-u` pointing at
                # another instance would list the wrong server's models.
                ok2, out2 = run_cmd(["ollama", "ps"],
                                    env={**os.environ, "OLLAMA_HOST": self.api_url})
            snap["raw_ps_ok"] = ok2
            snap["raw_ps"] = out2

        return snap

    def _ps_result(self, ep: Endpoint) -> dict:
        ok, data = ep.get_json("/api/ps")
        return {
            **ep.describe(),
            "models_ok": ok,
            "models": (data.get("models", []) if ok and isinstance(data, dict) else []),
            "models_err": "" if ok else str(data),
        }

    def _llama_swap_result(self, ep: Endpoint) -> dict:
        """The llama-swap catalog, shaped like `_ps_result`'s output.

        llama-swap has no single call equivalent to `/api/ps`: `/v1/models`
        lists every *configured* model (loaded or not — worth keeping, unlike
        Ollama where an unloaded model is simply invisible), and `/running`
        gives the precise starting/ready state plus ttl/port for whichever
        ones are actually up. Each model's own catalog id is the join key —
        no digest/context-length heuristics needed, unlike Ollama's runners.
        """
        ok, data = ep.get_json("/v1/models")
        catalog = data.get("data", []) if ok and isinstance(data, dict) else []
        models: list[dict] = [{
            "name": m.get("id", ""),
            "description": m.get("description", ""),
            "state": (m.get("status") or {}).get("value") or "unknown",
            "ttl": None,
            "port": None,
            "running": False,
        } for m in catalog]
        by_name = {m["name"]: m for m in models}

        # `running` is what counts as loaded (Prometheus, --json): membership
        # in /running, or — when that call fails — the catalog's own status.
        ok2, running = ep.get_json("/running")
        if not ok2:
            for m in models:
                m["running"] = m["state"] not in ("unloaded", "unknown")
        for r in (running.get("running", []) if ok2 and isinstance(running, dict) else []):
            name = r.get("model", "")
            m = by_name.get(name)
            if m is None:
                m = {"name": name, "description": r.get("description", "")}
                models.append(m)
                by_name[name] = m
            m["state"] = r.get("state") or m.get("state", "unknown")
            m["running"] = True
            m["ttl"] = r.get("ttl")
            self._ttl_left(ep, m)
            proxy = str(r.get("proxy", ""))
            m["port"] = proxy.rsplit(":", 1)[-1] if ":" in proxy else None

        return {
            **ep.describe(),
            "models_ok": ok,
            "models": models,
            "models_err": "" if ok else str(data),
        }

    def _lm_studio_result(self, ep: Endpoint) -> dict:
        """LM Studio's downloaded models, loaded ones first, shaped like
        `_ps_result`'s output."""
        ok, data = ep.get_json(MODELS_PATH)
        rows = model_rows(data) if ok else None
        err = ""
        if not ok:
            err = str(data)
            if "refused" in err and is_loopback_url(ep.url):
                err += " — is the server on? `lms server start`"
        elif rows is None:
            err = f"no {MODELS_PATH} (LM Studio 0.4+): {reply_error(data) or 'unexpected reply'}"
        return {**ep.describe(), "models_ok": rows is not None, "models": rows or [],
                "models_err": err}

    def _strata_result(self, ep: Endpoint) -> dict:
        """Strata's one model, plus `activity`: the request in progress and the
        totals. /metrics only adds to /v1/status, so losing it is not an error."""
        ok, status = ep.get_json(STATUS_PATH)
        if not ok or not is_status(status):
            err = str(status) if not ok else f"{STATUS_PATH}: not a Strata server"
            if not ok and "refused" in err and is_loopback_url(ep.url):
                err += " — is the server on? `strata launch`"
            return {**ep.describe(), "models_ok": False, "models": [], "models_err": err}
        ok, metrics = ep.get_json(METRICS_PATH)
        if not ok:
            metrics = None
        return {**ep.describe(), "models_ok": True, "models": strata_rows(status, metrics),
                "models_err": "", "activity": strata_activity(status, metrics)}

    def _ttl_left(self, ep: Endpoint, m: dict) -> None:
        """`ttl_left` (s) and an Ollama-style `expires_at` for a ready model
        whose last use the event stream has seen; absent otherwise."""
        w = self._activity.get(ep.label)
        ttl = m.get("ttl")
        if w is None or not ttl or m.get("state") != "ready":
            return
        since = w.idle_since(m["name"])
        if since is None:
            return
        left = max(0.0, ttl - (time.monotonic() - since))
        m["ttl_left"] = round(left)
        m["expires_at"] = (datetime.now(timezone.utc) + timedelta(seconds=left)).isoformat()

    def _comfyui_result(self, ep: Endpoint) -> dict:
        """ComfyUI's queue, the models of its running and recent jobs, and the
        catalog, shaped like `_ps_result`'s output.

        `/queue` decides `models_ok`: it is the call that says the server is
        up. A failed `/history` only costs the *recent* rows.
        """
        ok, queue = ep.get_json("/queue")
        if not ok:
            return {**ep.describe(), "models_ok": False, "models": [],
                    "models_err": str(queue), "queue": None, "catalog": None}
        ok2, history = ep.get_json(f"/history?max_items={HISTORY_ITEMS}")
        summary = queue_summary(queue)
        return {
            **ep.describe(),
            "models_ok": True,
            "models": models_in_use(queue, history if ok2 else None),
            "models_err": "",
            "queue": summary,
            "job": self._comfyui_job(ep, queue, summary["prompt_id"]),
            "last_job": last_job(history) if ok2 else None,
            "websocket": self._comfyui_ws_state(ep),
            "catalog": self._comfyui_catalog(ep),
        }

    def _comfyui_ws_state(self, ep: Endpoint) -> str | None:
        """connected / connecting / the last error; None when not followed
        (one-shot --json and --prometheus)."""
        w = self._activity.get(ep.label)
        if not isinstance(w, ComfyProgress):
            return None
        return "connected" if w.connected else (w.error or "connecting")

    def _comfyui_job(self, ep: Endpoint, queue: Any, pid: str | None) -> dict | None:
        """The running job: node, step x/y and ETA from /ws when mtop sees its
        events (`live`), else only how long it has been running.

        ComfyUI publishes no start time for a running job (/ws sends
        `execution_start` only to the job's own client), so the time counts
        from when mtop first found the job running in /queue. That is the
        start, to within one cycle, when the previous /queue read showed
        something else (`elapsed_exact`); on mtop's first read it is only a
        lower bound.
        The ETA covers the current node's steps only (the sampler, usually
        nearly all of the job), at the rate of the steps done so far.
        """
        polled_before = ep.label in self._queue_polled
        self._queue_polled.add(ep.label)
        if pid is None:
            self._job_seen.pop(ep.label, None)
            return None
        now = time.monotonic()
        seen = self._job_seen.get(ep.label)
        if seen is None or seen[0] != pid:
            seen = self._job_seen[ep.label] = (pid, now, polled_before)
        w = self._activity.get(ep.label)
        p = w.job(pid) if isinstance(w, ComfyProgress) else None
        started = p["started"] if p and p["started"] is not None else None
        value, total = (p["value"], p["max"]) if p else (None, None)
        eta = None
        if p and p["node_started"] is not None and value and total and value < total:
            eta = round((now - p["node_started"]) / value * (total - value), 1)
        node = p["node"] if p else None
        return {
            "prompt_id": pid,
            "live": p is not None,
            "queued_by_client": queued_by_client(queue, pid),
            "node": node,
            "node_class": node_class(queue, pid, node),
            "value": value,
            "max": total,
            "elapsed": round(now - (started if started is not None else seen[1]), 1),
            "elapsed_exact": started is not None or seen[2],
            "eta": eta,
            "cached": p["cached"] if p else None,
        }

    def _comfyui_catalog(self, ep: Endpoint) -> dict | None:
        """/models folder counts, re-read every CATALOG_TTL seconds — one
        request per folder, and the files change only when someone adds one."""
        hit = self._catalog.get(ep.label)
        if hit is not None and time.monotonic() - hit[0] < CATALOG_TTL:
            return hit[1]
        ok, folders = ep.get_json("/models")
        if not ok or not isinstance(folders, list):
            return hit[1] if hit else None
        lists: dict[str, list] = {}
        for f in folders:
            if not isinstance(f, str) or f in NON_MODEL_FOLDERS:
                continue
            ok2, files = ep.get_json(f"/models/{f}")
            if ok2 and isinstance(files, list):
                lists[f] = files
        counts = catalog_counts(lists)
        self._catalog[ep.label] = (time.monotonic(), counts)
        return counts

    @staticmethod
    def _server_gpu_mib(pid: int | None, gpus: list[dict] | None) -> int | None:
        """Device memory NVML charges the server process tree, in MiB.

        ComfyUI runs its models in its own process, so this is the one direct
        sign of whether the *recent* models are still resident: it drops when
        ComfyUI frees them. None without a pid or per-process GPU data.
        """
        if not pid or not gpus or not any("procs" in g for g in gpus):
            return None
        pids = set(process_tree(pid)) if IS_LINUX else {pid}
        return sum(int(p.get("mem_mib") or 0) for g in gpus for p in g.get("procs") or []
                   if p.get("pid") in pids)

    def _fetch_one(self, ep: Endpoint) -> dict:
        if self.backend == "comfyui":
            return self._comfyui_result(ep)
        if self.backend == "lm-studio":
            return self._lm_studio_result(ep)
        if self.backend == "strata":
            return self._strata_result(ep)
        return (self._llama_swap_result(ep) if self.backend == "llama-swap"
               else self._ps_result(ep))

    def _fetch_models(self) -> list[dict]:
        """/api/ps from every endpoint. Order matches self.endpoints.

        The primary is awaited in full (its timeout bounds the cycle, as with
        a single endpoint). Extras share one EXTRA_WAIT budget after that;
        whichever has not answered keeps its request running in the pool and
        the cycle reuses its last answer, flagged `pending`, so a dead remote
        costs the screen nothing but a marker. A pending request is not
        re-submitted until it finishes, so nothing piles up.
        """
        if self._pool is None:
            res = self._fetch_one(self.endpoints[0])
            res["version"] = self._versions.get(res["label"])
            return [res]

        futs: dict[str, concurrent.futures.Future] = {}
        for ep in self.endpoints:
            f = self._ps_pending.get(ep.label)
            if f is None or f.done():
                f = self._pool.submit(self._fetch_one, ep)
                self._ps_pending[ep.label] = f
            futs[ep.label] = f

        results: list[dict] = []
        deadline: float | None = None
        for i, ep in enumerate(self.endpoints):
            f = futs[ep.label]
            if i == 0:
                res = f.result()
                deadline = time.monotonic() + EXTRA_WAIT
            else:
                try:
                    res = f.result(timeout=max(0.0, deadline - time.monotonic()))
                except concurrent.futures.TimeoutError:
                    last = self._ps_last.get(ep.label)
                    res = dict(last) if last else {
                        **ep.describe(), "models_ok": False, "models": [],
                        "models_err": f"no answer within {EXTRA_WAIT:g}s"}
                    res["pending"] = True
            if not res.get("pending"):
                self._ps_last[ep.label] = res
            res["version"] = self._versions.get(ep.label)
            results.append(res)
        return results

    def _fetch_versions(self) -> None:
        """/api/version per endpoint, refreshed on the slow path.

        Same non-blocking rule as _fetch_models: submit, wait EXTRA_WAIT for
        all, keep whatever answered; the rest is read on a later slow cycle.
        llama-swap answers the same path with {"version": "v256", ...} in
        current builds; an older one that 404s is not asked again. ComfyUI
        has it as `system.comfyui_version` in /system_stats, Strata its engine's
        version in /v1/status. LM Studio has no
        such call, and would log an error for each attempt.
        """
        if self.backend == "lm-studio":
            return
        def one(ep: Endpoint) -> tuple[str, str | None]:
            if self.backend == "comfyui":
                ok, stats = ep.get_json("/system_stats", timeout=3)
                system = stats.get("system") if ok and isinstance(stats, dict) else None
                v = str((system or {}).get("comfyui_version") or "")
                return ep.label, (v or None)
            if self.backend == "strata":
                ok, status = ep.get_json(STATUS_PATH, timeout=3)
                v = status.get("engine") if ok and is_status(status) else None
                return ep.label, (v if isinstance(v, str) and v else None)
            ok, ver = ep.get_json("/api/version", timeout=3)
            if not ok and str(ver).startswith("HTTP 404"):
                self._no_version.add(ep.label)
            v = str(ver.get("version") or "") if ok and isinstance(ver, dict) else ""
            return ep.label, (v or None)

        if self._pool is None:
            if self.endpoints[0].label not in self._no_version:
                label, v = one(self.endpoints[0])
                self._versions[label] = v
            return
        for ep in self.endpoints:
            if ep.label in self._no_version:
                continue
            f = self._ver_pending.get(ep.label)
            if f is None or f.done():
                if f is not None and f.done() and not f.cancelled():
                    label, v = f.result()
                    self._versions[label] = v
                self._ver_pending[ep.label] = self._pool.submit(one, ep)
        done, _ = concurrent.futures.wait(list(self._ver_pending.values()), timeout=EXTRA_WAIT)
        for f in done:
            label, v = f.result()
            self._versions[label] = v

    def _record_history(self, snap: dict) -> None:
        def push(key: str, value: float | None) -> None:
            if value is None:
                return
            self._history.setdefault(key, deque(maxlen=HISTORY_LEN)).append(round(value, 1))

        stats = snap.get("res_stats") or {}
        if stats:
            cpu_raw = stats.get("cpu_pct")
            if cpu_raw is None:
                cpu_raw = to_float(str(stats.get("cpu", "")).rstrip("%"))
            ncpu = snap.get("cpu_limit") or host_cpu_count()
            push("cpu", min(cpu_raw / ncpu, 100.0) if cpu_raw is not None else None)
            push("mem", to_float(str(stats.get("mem_pct", "")).rstrip("%")))
        for g in snap.get("gpus") or []:
            key = f"gpu:{g.get('vendor')}:{g.get('index')}"
            push(key + ":util", to_float(g.get("util")))
            used, total = to_float(g.get("mem_used")), to_float(g.get("mem_total"))
            push(key + ":mem", used / total * 100.0 if used is not None and total else None)

    def _build_log_source(self, mode: str) -> LogSource | None:
        if mode == "docker" and self.runtime is not None:
            return ContainerLogs(self.runtime, self.container)
        if mode == "local" and self.backend == "lm-studio":
            return LmStudioLogs()
        if mode == "local" and IS_LINUX and self.backend != "comfyui":
            swap = self.backend == "llama-swap"
            if (systemd_llama_swap() if swap else systemd_ollama()) is None:
                return None
            unit = "llama-swap.service" if swap else "ollama.service"
            # A unit with StandardOutput=append:/file leaves only systemd's
            # own start/stop lines in the journal; the server log is the file.
            path = systemd_output_file(unit, user=swap)
            if path:
                return FileLogs(path)
            return JournalLogs(run_cmd, unit, user=swap)
        return None

    def reset_log_source(self) -> None:
        """Re-probe the log source on the next read (the `l` key toggles)."""
        self._log_mode = None

    def _read_logs(self, mode: str) -> dict:
        """Tail the server log; request stats over the fetched lines."""
        if self._log_mode != mode:
            # Probed once per mode, including a *missing* source: a manual
            # `ollama serve` would otherwise cost a `systemctl show` per cycle.
            self._log_source = self._build_log_source(mode)
            self._log_mode = mode
        src = self._log_source
        if src is None:
            why = ("no log source in api mode" if mode != "local"
                   else "a local ComfyUI logs to its own terminal" if self.backend == "comfyui"
                   else "Strata's log is not read yet: `strata logs`" if self.backend == "strata"
                   else "a manual `ollama serve` logs to its own terminal")
            return {"source": None, "ok": False, "error": why, "lines": [], "requests": None}
        ok, res = src.tail(max(LOG_FETCH, self.log_lines))
        if not ok:
            return {"source": src.name, "ok": False, "error": str(res), "lines": [],
                    "requests": None}
        lines = [(ts, strip_ansi(text)) for ts, text in res]
        return {
            "source": src.name, "ok": True, "error": "",
            "lines": [{"ts": ts, "text": text, "level": line_level(text)}
                      for ts, text in lines[-self.log_lines:]],
            # ComfyUI and LM Studio log no access lines with a status and a
            # latency: the stats would always read zero.
            "requests": (None if self.backend in ("comfyui", "lm-studio", "strata")
                         else request_stats(lines)),
        }

    def _server_info(self, mode: str, pid: int | None) -> dict:
        """Ollama version + the inference-relevant environment it was started with."""
        info: dict = {"version": None, "env": {}, "env_source": None}
        self._fetch_versions()
        info["version"] = self._versions.get(self.primary.label)
        if mode == "docker" and self._last_inspect:
            info["env"] = inference_env(self._last_inspect.get("env") or [])
            info["env_source"] = "container"
        elif mode == "local" and pid and IS_LINUX:
            pairs = read_proc_environ(pid)
            if pairs is not None:
                info["env"], info["env_source"] = inference_env(pairs), "process"
                if self.backend == "llama-swap":
                    self._add_runner_env(info)
            elif self.backend not in ("comfyui", "lm-studio", "strata"):  # no unit to fall back on
                sd = (systemd_environment("llama-swap.service", user=True)
                     if self.backend == "llama-swap" else systemd_environment())
                if sd is not None:
                    info["env"], info["env_source"] = inference_env(sd), "systemd"
        return info

    def _add_runner_env(self, info: dict) -> None:
        """Fold the model servers' environment into llama-swap's.

        VLLM_* / HF_* are usually exported by the per-model launcher script,
        so they exist only in the runner processes. A variable the runners
        disagree on shows every value, `a | b`.
        """
        values: dict[str, list[str]] = {}
        nread = 0
        for r in (self._res_stats or {}).get("runners") or []:
            pairs = read_proc_environ(r["pid"]) if r.get("pid") else None
            if pairs is None:
                continue
            nread += 1
            for k, v in inference_env(pairs).items():
                if v not in values.setdefault(k, []):
                    values[k].append(v)
        if not nread:
            return
        # The runner's value is the effective one where both set a variable.
        env = {**info["env"], **{k: " | ".join(vs) for k, vs in values.items()}}
        info["env"] = dict(sorted(env.items()))
        info["env_source"] = f"process + {nread} runner{'s' if nread > 1 else ''}"

    # -- local (bare-metal) process source -------------------------------------

    def _local_status(self) -> tuple[str, int | None, str, float | None]:
        """(status, pid, uptime_str, cpu_limit) for a bare-metal ollama/llama-swap server.

        Prefers systemd (gives a real activating/failed distinction, the
        MainPID and any CPUQuota=) and falls back to a /proc or pgrep scan for
        a manual launch.
        """
        pid: int | None = None
        status = "not found"
        cpu_limit: float | None = None
        is_swap = self.backend == "llama-swap"
        if self.backend == "comfyui":
            pid = find_comfyui_pid(self.api_port)
            if pid is not None:
                status = "running"
        elif self.backend == "lm-studio":
            pid = self._find_lm_studio()
            if pid is not None:
                status = "running"
        elif self.backend == "strata":
            pid = self._find_strata()
            if pid is not None:
                status = "running"
        elif IS_LINUX:
            sd = systemd_llama_swap() if is_swap else systemd_ollama()
            if sd is not None:
                status, pid, cpu_limit = sd
                pid = pid or None
        if pid is None and self.backend not in ("comfyui", "lm-studio", "strata"):
            pid = (find_llama_swap_pid(self.api_port) if is_swap
                  else find_ollama_pid(self.api_port))
            if pid is not None:
                status = "running"
        uptime = ""
        self._uptime_sec = None
        if pid and IS_LINUX:
            up = proc_uptime_sec(pid)
            if up is not None:
                uptime = fmt_duration(up)
                self._uptime_sec = up
        return status, pid, uptime, cpu_limit

    def _local_stats(self, pid: int) -> dict | None:
        """CPU/MEM for the local server process, in the same shape docker uses.

        CPU is reported summed-across-cores (docker's {{.CPUPerc}} convention),
        so the shared renderer's divide-by-cpu_limit produces a correct %.
        """
        total = total_ram_bytes()
        if IS_DARWIN:
            return self._local_stats_macos(pid, total)
        return self._local_stats_linux(pid, total)

    def _local_stats_linux(self, pid: int, total: int) -> dict | None:
        """CPU/MEM rolled up over the server process and its model runners.

        CPU deltas are computed per-pid and summed only over pids present in
        *both* samples. Summing the tree totals instead would report a huge
        spike the cycle a runner spawns (its accumulated ticks appear at once)
        and a clamped-to-zero dip the cycle one exits.
        """
        children = proc_children_map()
        tree = process_tree(pid, children)
        ticks_by_pid: dict[int, int] = {}
        rss = 0
        pss = 0
        pss_complete = True
        runners: list[dict] = []
        for p in tree:
            t = read_proc_cpu_ticks(p)
            if t is not None:
                ticks_by_pid[p] = t
            r = read_proc_rss_bytes(p)
            if r is not None:
                rss += r
            q = read_proc_pss_bytes(p)
            if q is None:
                pss_complete = False
            else:
                pss += q
            if p != pid:
                # cmdline is one extra read on a /proc entry we already opened,
                # and it is the only source for the effective inference config.
                info = self._parse_argv(read_proc_cmdline(p) or [])
                if info:
                    info["pid"] = p
                    info["rss"] = r
                    runners.append(info)
        if not ticks_by_pid:
            return None
        if self.backend == "llama-swap":
            runners += self._generic_runners(pid, children, runners)

        now = time.monotonic()
        cpu_pct = 0.0
        prev = self._cpu_prev
        if prev is not None and prev[0] == pid:
            dt = now - prev[2]
            if dt > 0:
                delta = sum(ticks_by_pid[p] - prev[1][p]
                            for p in ticks_by_pid if p in prev[1])
                cpu_pct = delta / CLK_TCK / dt * 100.0
        self._cpu_prev = (pid, ticks_by_pid, now)

        # PSS when every process in the tree was readable, else RSS. Mixed
        # accounting would be worse than either: silently omitting a runner's
        # share is a bigger error than double-counting shared library pages.
        mem = pss if (pss_complete and pss) else rss
        mem_pct = (mem / total * 100.0) if total else 0.0
        cpu_pct = max(0.0, cpu_pct)
        return {
            "cpu": f"{cpu_pct:.2f}%",
            "mem_usage": f"{mem / 1024**3:.1f}GiB / {total / 1024**3:.1f}GiB",
            "mem_pct": f"{mem_pct:.1f}%",
            "mem_kind": "pss" if (pss_complete and pss) else "rss",
            "procs": len(tree),
            "runners": runners,
            "cpu_pct": round(cpu_pct, 2),
            "mem_used_bytes": int(mem),
            "mem_limit_bytes": int(total),
        }

    def _generic_runners(self, pid: int, children: dict[int, list[int]],
                         known: list[dict]) -> list[dict]:
        """llama-swap upstreams no full parser recognized.

        Each direct child of llama-swap is one model server (its launchers
        `exec`), so a child with no vLLM/llama-server runner anywhere in its
        subtree becomes a runner of its own, named by its program.
        """
        known_pids = {r["pid"] for r in known}
        out: list[dict] = []
        for c in children.get(pid, []):
            if known_pids & set(process_tree(c, children)):
                continue
            info = parse_generic_argv(read_proc_cmdline(c) or [])
            if info:
                info["pid"] = c
                info["rss"] = read_proc_rss_bytes(c)
                out.append(info)
        return out

    def _local_stats_macos(self, pid: int, total: int) -> dict | None:
        """Same tree rollup as Linux, but from one `ps -ax` snapshot.

        No /proc, and no PSS equivalent that does not need root, so this is
        RSS-based and will over-count pages shared between the runners.
        """
        ok, out = run_cmd(["ps", "-axo", "pid=,ppid=,%cpu=,rss=,args="], timeout=3)
        if not ok or not out.strip():
            return None
        procs: dict[int, tuple[int, float, float]] = {}
        argv: dict[int, list[str]] = {}
        children: dict[int, list[int]] = {}
        for line in out.splitlines():
            f = line.split()
            if len(f) < 4 or not f[0].isdigit() or not f[1].isdigit():
                continue
            p, pp = int(f[0]), int(f[1])
            procs[p] = (pp, to_float(f[2]) or 0.0, (to_float(f[3]) or 0.0) * 1024)
            argv[p] = f[4:]
            children.setdefault(pp, []).append(p)
        if pid not in procs:
            return None

        tree = process_tree(pid, children)
        cpu_pct = sum(procs[p][1] for p in tree if p in procs)
        rss = sum(procs[p][2] for p in tree if p in procs)
        runners = []
        for p in tree:
            if p == pid:
                continue
            info = self._parse_argv(argv.get(p, []))
            if info:
                info["pid"] = p
                info["rss"] = procs[p][2] if p in procs else None
                runners.append(info)
        mem_pct = (rss / total * 100.0) if total else 0.0
        return {
            "cpu": f"{cpu_pct:.2f}%",
            "mem_usage": f"{rss / 1024**3:.1f}GiB / {total / 1024**3:.1f}GiB",
            "mem_pct": f"{mem_pct:.1f}%",
            "mem_kind": "rss",
            "procs": len(tree),
            "runners": runners,
            "cpu_pct": round(cpu_pct, 2),
            "mem_used_bytes": int(rss),
            "mem_limit_bytes": int(total),
        }

    def _inspect_container(self) -> tuple[str, str, float | None, int | None]:
        """(status, uptime, effective_cpu_limit, init_pid) from one inspect.

        CPU limit comes from HostConfig (NanoCpus for --cpus, quota/period
        for --cpu-quota); falls back to host core count. This makes the CPU
        bar normalize against what the container can actually use instead
        of the host total (a --cpus=4 container saturating on a 32-core
        host previously showed 12.5%).
        """
        rt = self.runtime
        info = rt.inspect(self.container) if rt is not None else None
        self._last_inspect = info
        if not info:
            return "not found", "", None, None
        status = info["status"]
        uptime = ""
        self._uptime_sec = None
        if status == "running" and info["started_at"]:
            uptime = relative_time(info["started_at"]).replace(" ago", "")
            started = parse_iso(info["started_at"])
            if started is not None:
                self._uptime_sec = max(
                    0.0, (datetime.now(timezone.utc) - started).total_seconds())

        cpu_limit: float | None = None
        nano, quota = info["nano_cpus"], info["cpu_quota"]
        period = info["cpu_period"] or 100000
        if nano > 0:
            cpu_limit = nano / 1e9
        elif quota > 0 and period > 0:
            cpu_limit = quota / period
        if not cpu_limit or cpu_limit <= 0:
            cpu_limit = host_cpu_count()
        return status, uptime, cpu_limit, info["pid"]

    def _docker_stats_read(self) -> dict | None:
        rt = self.runtime
        stats = rt.stats(self.container) if rt is not None else None
        if stats and "mem_used_bytes" not in stats:
            # CLI path: only the docker-formatted strings; derive the numbers
            # the exporters want.
            used, _, limit = str(stats.get("mem_usage", "")).partition("/")
            stats["mem_used_bytes"] = parse_size(used)
            stats["mem_limit_bytes"] = parse_size(limit)
            stats["cpu_pct"] = to_float(str(stats.get("cpu", "")).rstrip("%"))
        return stats

    def _docker_runners(self, init_pid: int | None) -> list[dict] | None:
        """Runner argv for a containerized Ollama.

        Preferred path: walk the container init PID's tree on the *host* /proc.
        Same kernel, so the runners are visible there, and it costs no exec.
        Falls back to one `docker exec` reading every cmdline in the container's
        PID namespace — needed when mtop itself runs containerized without the
        host PID namespace, at the price of no per-runner RSS.
        """
        runners: list[dict] = []
        if init_pid and IS_LINUX:
            for p in process_tree(init_pid):
                info = self._parse_argv(read_proc_cmdline(p) or [])
                if info:
                    info["pid"] = p
                    info["rss"] = read_proc_rss_bytes(p)
                    runners.append(info)
            if runners:
                return runners

        # `head -c` on a glob emits '==> /proc/N/cmdline <==' separators, which
        # is the cheapest way to get every argv out in a single exec.
        rt = self.runtime
        if rt is None:
            return runners or None
        ok, out = rt.exec(self.container,
                          ["sh", "-c", "head -c 4096 /proc/[0-9]*/cmdline 2>/dev/null"],
                          timeout=5)
        if not ok or not out:
            return runners or None
        pid_now: int | None = None
        for chunk in out.split("==> "):
            if not chunk.strip():
                continue
            head, _, body = chunk.partition(" <==")
            try:
                pid_now = int(head.split("/")[2])
            except (IndexError, ValueError):
                continue
            args = [a for a in body.split("\0") if a.strip()]
            if len(args) < 2:
                args = [a for a in body.split() if a]
            info = self._parse_argv(args)
            if info:
                info["pid"] = pid_now
                info["rss"] = None
                info["pid_ns"] = "container"    # not host PIDs: no NVML join
                runners.append(info)
        return runners or None

    # -- GPU -------------------------------------------------------------------

    def _build_gpu_providers(self) -> list[GpuProvider]:
        """Every provider that could plausibly answer on this host.

        The registry runs all of them and concatenates the results, so a box
        with an NVIDIA card *and* a Radeon shows both. v0.3.0 memoized a single
        winning strategy and structurally could not.
        """
        def nvidia_attempts() -> list[tuple[str, Any]]:
            attempts: list[tuple[str, Any]] = [("host", run_cmd)]   # host first
            rt = self.runtime if self.use_docker else None
            if rt is not None:
                def in_container(cmd: list[str], timeout: int = 5) -> tuple[bool, str]:
                    return rt.exec(self.container, cmd, timeout)
                attempts.append(("container", in_container))
            return attempts

        providers: list[GpuProvider] = [
            NvmlProvider(),                     # driver library: no fork, per-pid VRAM
            NvidiaSmiProvider(nvidia_attempts),  # superseded when NVML answers
        ]
        if IS_LINUX:
            providers += [
                AmdSysfsProvider(),
                RocmSmiProvider(run_cmd),
                IntelSysfsProvider(),
                TegraUnifiedProvider(read_unified_memory),
            ]
        if IS_DARWIN:
            providers.append(AppleGpuProvider(run_cmd))
        return providers

    def _gpu_read(self) -> list[dict] | None:
        if self._gpu_monitor is None:
            self._gpu_monitor = GpuMonitor(self._build_gpu_providers(),
                                           time.monotonic)
        return self._gpu_monitor.collect()
