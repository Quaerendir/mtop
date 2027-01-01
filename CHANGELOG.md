# Changelog

## 0.19.0 — 2027-01-01

### Added
- **Strata backend (experimental).** `--backend strata` monitors a
  [Strata](https://github.com/Niko1221/Strata) server: the model with its
  context, KV format and drafting, live tokens/s and prompt progress, totals
  since the start, and the CPU and memory of its process tree. Monitoring only:
  `--control` is refused and the log is not read. Strata's API still changes
  between releases, so fields may go missing.

## 0.18.0 — 2026-12-27

### Added
- **LM Studio backend.** `--backend lm-studio` lists the downloaded models from
  `/api/v1/models`, loaded ones first with their context, parallel slots and
  engine, plus the CPU and memory of LM Studio's process tree and its server
  log. With `--control`, `L` loads and `s` unloads the selected model.

### Fixed
- **"Ollama process is not found"** on the waiting screen now names the
  backend being monitored.

## 0.17.1 — 2026-12-14

### Changed
- **Docs.** README, the project site and the `--backend` help now mention SGLang
  next to vLLM for the llama-swap backend.

## 0.17.0 — 2026-12-14

### Added
- **SGLang upstreams (llama-swap backend).** `python -m sglang.launch_server`
  (and `sglang serve`) is now parsed like `vllm serve`: context length
  (`--context-length`), `--mem-fraction-static`, quantization, TP size, MoE
  runner backend and speculative algorithm show up in the runners table, and
  the runner is joined to the llama-swap catalog by `--served-model-name`.
  Previously it appeared only as a generic upstream (`sglang.launch_server`,
  port and context).

## 0.16.2 — 2026-10-13

### Changed
- **Description.** mtop is now described as "htop for local AI inference"
  (Ollama, llama-swap/vLLM and ComfyUI) instead of "htop for Ollama" — in the
  README, the PyPI summary, `--help` and the package docstring.

## 0.16.1 — 2026-10-12

### Changed
- **README:** new screenshots (v0.16.0 on Ollama, and ComfyUI during a
  render), and the ComfyUI section rewritten with a per-section
  Ollama/ComfyUI table.

### Fixed
- **Images on the PyPI page.** The README referred to its screenshots by
  relative paths (`docs/screenshot.png`), which PyPI does not resolve, so
  the project page showed broken images. They are now absolute GitHub URLs.

## 0.16.0 — 2026-10-12

### Added
- **ComfyUI job progress.** A line under the catalog shows the running job's
  node, step x/y with a bar, elapsed time and ETA, read from ComfyUI's
  websocket (`/ws`) by a small stdlib WebSocket client (`mtop.wsclient`).
  ComfyUI sends progress only to the client that queued a job (to everyone
  when it was queued without a `client_id`, as scripts do). For a job from a
  browser tab, the line says so and shows only the elapsed time. When idle, it
  shows the last job's outcome and duration from `/history`. Prometheus:
  `mtop_comfyui_job_elapsed_seconds`, `mtop_comfyui_job_progress_ratio`,
  `mtop_comfyui_websocket_up`.
- **`--control` with ComfyUI**: `s` cancels the running job
  (`/api/jobs/<id>/cancel`, falling back to `/interrupt`), `C` clears the
  pending queue, `F` unloads all models (`/free`); each asks y/N first.
- **`--backend comfyui`.** Monitors ComfyUI. Its API cannot say which models
  are in memory, so mtop reads the loader nodes of the running job (`/queue`,
  state `in use`) and of the last 20 finished jobs (`/history`, state
  `recent`, with when each model was last used). Above the table: the queue,
  the GPU memory NVML charges the ComfyUI process tree (it drops when ComfyUI
  frees the models) and the `/models` catalog per folder, with files under a
  Hugging Face hub cache counted once, apart. Defaults: `http://localhost:8188`,
  container `comfyui`; `--mode local` finds a `python main.py` from a ComfyUI
  checkout. Version from `/system_stats`. Prometheus: `mtop_comfyui_info`,
  `mtop_comfyui_queue_jobs`, `mtop_comfyui_gpu_memory_bytes`,
  `mtop_comfyui_model_last_used_seconds`. LOGS shows the container log
  without request stats (ComfyUI logs no access lines). Checked live
  against ComfyUI 0.37.0 in Docker on a GB10.

### Fixed
- **ANSI color codes no longer show up in LOGS.** ComfyUI colors its log
  (`^[[32m[INFO]^[[0m`); escape sequences are now stripped before display and
  before the request stats.
- **Live TTL under llama-swap v259+.** v259 moved the access log off
  `/api/events` to `/api/events/logs` (`source: http`), so `/upstream/<model>/...`
  calls stopped counting as activity and the TTL countdown overstated the time
  left. mtop now also follows `/api/events/logs?stream=http`. Older servers answer
  that path with an error; mtop asks again once a minute and keeps reading the
  access log from `/api/events` as before. Checked live against v263.

## 0.15.1 — 2026-10-06

### Fixed
- **`t` no longer shows "Keeping x loaded for 2h" over the old EXPIRES.**
  The result went to the footer as soon as Ollama answered, while the
  table waited for the next collection, up to one interval later. Now a
  finished action wakes the collector at once (`Collector.refresh()`), and
  the footer says `Extending x…` until a snapshot taken after the action is
  on screen (at most 3 s). The same goes for stop and load.

### Changed
- The `?` overlay ends with the author and the project page:
  `by Quaerendir · github.com/Quaerendir/mtop`.

## 0.15.0 — 2026-10-06

### Added
- **`?` shows every key** in a framed overlay: what it does, which sections
  are on, the version and the container runtime. Any key closes it.
- **README demo of `--control`:** an asciinema recording
  (`docs/demo-control.cast`) and its GIF: load from the picker, keep-alive,
  pull with progress, `?`, stop. `tools/demo-control.sh` records and renders
  it again (tmux, `uvx asciinema`, agg).

### Changed
- **Shorter footer.** Under `--control` it was 187 columns and lost
  `l: logs` and more on a 136-column terminal; now it is ~110:
  `q quit  +- 2.0s │ ↑↓ select  s stop  t keep  L load  P pull │ o ps  r runners  e env  l logs │ ? help`.
  Keys are bold, a toggle that is on has a green label instead of `[on]`.
  When the terminal is narrower, whole groups drop out from the end (view
  toggles, then model keys); `q quit` and `? help` stay.
- The version and `via <runtime>` left the footer: the version was already
  in the header's title, the runtime now follows the container name there
  (`container: ● ollama · docker-api`).

## 0.14.0 — 2026-10-06

### Added
- **Pull a model with progress (`P`, `--control`, Ollama).** Type a name
  (`Tab` picks the endpoint when there are several), `Enter` streams
  `POST /api/pull`. A row above the footer shows a bar, bytes done/total,
  speed, ETA and the layer being fetched; stop, load and keep-alive work
  while it runs. `X` cancels at once (Ollama keeps the finished layers, so
  pulling again resumes). Errors come from Ollama's own message
  (`pull model manifest: file does not exist`). One pull at a time.

### Fixed
- **`q` hung under `--backend llama-swap`** until llama-swap sent its next
  event (20 s and more on an idle server). Closing the `/api/events` stream
  from the UI thread waited for the reader thread's lock; the socket is now
  shut down instead, and `q` exits in ~0.1 s.

### Changed
- `ModelControl` (the `--control` actions) moved from `ui.py` to the new
  `control.py`; it reports what kind of notice it has and `ui.py` picks the
  colors. `ui.py` is down from ~1350 to ~1100 lines.

## 0.13.5 — 2026-10-06

### Fixed
- **llama-swap upstreams other than vLLM and llama-server were invisible.** A
  wrapper such as `basal-serve` (or SGLang) left RUNNERS empty and its GPU
  memory as a bare `pid N`. Every direct child of llama-swap with no parsed
  runner below it is now a runner named by its program, joined to the
  catalog by `--name`/`--served-model-name` or port.
- **RUNNERS VRAM showed `—` for vLLM and llama-swap upstreams.** It now falls
  back to the device memory NVML charges the runner.
- **`+Nr` in the header counted llama-swap's `nvidia-smi` child** and vLLM's
  worker processes. Under llama-swap it now counts runners.
- **SERVER CONFIG was empty under llama-swap** when the per-model launcher
  exported `VLLM_*` / `HF_*`. The runners' environment is merged in
  (`source: process + N runners`); values that differ between runners show
  as `a | b`.
- Request latency under 100 ms shows in ms (`p50 0.54ms`, not `0.00053s`).

### Changed
- README screenshot refreshed (0.13.5, Ollama on the Spark), plus a second
  one for `--backend llama-swap`. `tools/screenshot.py` draws with Pillow
  when no headless Chrome is installed.

## 0.13.4 — 2026-10-06

### Added
- **ACPI temperature next to the GPU's.** On the DGX Spark (GB10) the board's
  ACPI thermal zones read noticeably different from the GPU sensor that
  NVML/`nvidia-smi` report. The GPU section now ends with an `ACPI` line:
  the hottest `acpitz` zone, the spread across zones and the critical trip
  point, turning yellow 20°C and red 10°C below it. Read from
  `/sys/class/thermal` (Linux, no root); `acpi_thermal` in `--json`,
  `mtop_acpi_temperature_celsius{zone}` in Prometheus. Hidden with `--no-gpu`.

## 0.13.3 — 2026-10-04

### Fixed
- **llama-swap TTL showed the configured value, not the time left.**
  `/running` reports only the config's `ttl`. mtop now follows
  `/api/events` (inflight requests, `/upstream/<model>/…` access-log lines,
  the switch to `ready`) and counts down from the last use it saw. A model
  mtop has not yet seen used shows `≤<ttl>`. Models get `ttl_left` and an
  Ollama-style `expires_at` in `--json`, and `mtop_model_expires_seconds`
  in Prometheus, in the TUI and with `--watch`. Verified with llama-swap v256.

## 0.13.2 — 2026-09-30

### Added
- **`--control` with `--backend llama-swap`.** Previously refused. The
  cursor walks the whole catalog; `s` stops the selected model
  (`POST /api/models/unload/<model>`, one model, not `/unload`'s all), `L`
  starts it (`GET /upstream/<model>/health` — answers once the model is up,
  and llama-swap keeps starting it if mtop exits). Without groups in its
  config llama-swap runs one model at a time, so `L` asks
  `Load <model>? [y/N]` and names what it will stop while another model
  runs. `s` on a model that is not running and `t` (TTL is llama-swap
  config) explain themselves in the footer instead of doing nothing.
  Verified with llama-swap v256 on the Spark: load, swap warning, n/y,
  stop. `Endpoint.request` / `http_request` added for its text replies.
- **llama-swap version.** Current llama-swap (v256 tested) answers
  `/api/version` like Ollama does, so the header, per-endpoint titles and
  `server.version` in `--json` show it; Prometheus gets
  `mtop_llama_swap_info{version=…}` (not `mtop_ollama_info`). A llama-swap
  that 404s there is not asked again.

## 0.13.1 — 2026-09-30

### Added
- **Keep a model loaded longer (`--control`, `t`).** Asks for 30m / 2h /
  24h / forever (`1`–`4`, any other key cancels) and sends
  `POST /api/generate` with that `keep_alive` and the model's current
  `options.num_ctx` from `/api/ps`. The context matters: a keep-alive-only
  request counts as asking for default options, and Ollama 0.34 reloaded a
  model started with `num_ctx` 8192 at the Modelfile's 65536 — new runner,
  seconds of downtime. With `num_ctx` the runner stays and only the expiry
  moves (verified on the Spark: same runner PID, 8192 kept, 2h then forever).

## 0.13.0 — 2026-09-30

### Added
- **llama-swap logs from a file.** A unit with `StandardOutput=append:/path`
  (or `file:` / `truncate:`, read from `systemctl cat`, drop-ins included)
  leaves only systemd's start/stop lines in the journal; LOGS now follows
  the file instead — for `ollama.service` too. The first read takes the end
  of the file (64 KiB, not the whole 85 MB log of the test box); after that
  new lines are stamped when mtop reads them, because llama-swap writes no
  time, so the request rate counts from mtop's start. Truncation and
  rotation start over at the end.
- **llama-swap request stats.** Its `[INFO] Request <ip> "<METHOD> <path>
  HTTP/1.1" <status> <bytes> "<agent>" <duration>` lines count like Ollama's
  GIN lines; `/running`, `/v1/models` and `/health` (mtop's own polling)
  are monitor traffic. Query strings no longer hide a monitor path.
- **llama-server runners under llama-swap.** The llama-swap backend parsed
  only `vllm serve`, so GGUF models run through `llama-server` were missing
  from RUNNERS. Both argv shapes are recognised now; a `llama-server` joins
  the catalog by its upstream port (it has no served name), carries the
  llama-swap state like vLLM runners do, and an unmatched one shows its
  GGUF file name instead of `—`.

## 0.12.1 — 2026-09-30

Found testing `--backend llama-swap` live against llama-swap + vLLM
(Qwen3.8-27B) on a DGX Spark.

### Fixed
- **vLLM's GPU memory was not attributed to its model.** vLLM holds the CUDA
  context in a `VLLM::EngineCore` child of `vllm serve`, so NVML listed that
  child and the PID join with the runner found nothing: RUNNERS showed no
  card, `procs:` showed a bare PID with 70 GB, and `--json` /
  `--prometheus` had no `gpu` / `gpu_mem_mib` for the runner. A GPU process
  that is not a runner is now credited to the nearest runner among its
  ancestors (host `/proc`, at most 4 hops). Skipped for runners found
  through the in-container exec fallback, whose PIDs are not host PIDs
  (those runners now carry `pid_ns: "container"`).
- **`mtop_models_loaded` counted llama-swap's whole catalog** (7 on the
  test box, with one model running). Only models in `/running` count now;
  llama-swap models in `--json` gain `running: true|false` (from
  `/running`, or the catalog status when that call fails).
- **Ollama wording with llama-swap.** The header says "llama-swap Model
  Monitor", and an empty SERVER CONFIG no longer claims "no OLLAMA_*
  variables" — it says the VLLM_* / HF_* variables usually come from the
  per-model launcher, not from llama-swap's own environment.

### Changed
- `mtop_info` has a `backend` label (`ollama` or `llama-swap`). Existing
  series gain the label, so a query that matches on the exact label set
  needs updating.

## 0.12.0 — 2026-09-30

### Added
- **llama-swap + vLLM backend (`--backend llama-swap`).** Models from
  `/v1/models` + `/running` — the whole configured catalog with
  STATE / PORT / TTL, loaded or not — the user-level `llama-swap.service`,
  and `vllm serve` runner flags (gpu-util, quantization, tp) in RUNNERS.
  Defaults follow the backend: `http://localhost:8001` and a container named
  `llama-swap`, so `--mode auto` no longer locks onto an unrelated `ollama`
  container on a box that runs both. Ollama behaviour is unchanged.
- **Stopping models from the TUI (`--control`).** With the flag, the arrow
  keys move a cursor over the LOADED MODELS tables (across all `-u`
  endpoints) and `s` asks `Stop <model>? [y/N]`; `y` sends
  `POST /api/generate {"model": …, "keep_alive": 0}` — what `ollama stop`
  does — on a background thread, with the result in the footer. The cursor
  follows the model, not the row, so a reordered `/api/ps` cannot retarget
  it. Off by default: without `--control` mtop still only reads.
  `Endpoint.post_json` / `http_post_json` added for it.
- **Loading models from the TUI (`--control`).** `L` opens a list of the
  server's models from `/api/tags` (size, parameters, quantization; already
  loaded ones marked `●`) on the selected model's endpoint — `Tab` cycles
  endpoints. `Enter` loads the model with the server's own keep-alive; the
  footer counts the seconds until it is in memory (timeout 15 min).
  When the primary server is already at its model-count limit
  (`OLLAMA_MAX_LOADED_MODELS`, or Ollama's default of 3 per GPU when unset)
  the picker says so, and `Enter` on a model that is not resident asks
  `Load <model>? [y/N]` and names the models Ollama may unload for it.
  Only the primary's limit is known (its environment is what mtop reads),
  so other endpoints load without the question. `--control` is Ollama-only
  and refused with `--backend llama-swap`.

## 0.11.2 — 2026-09-14

### Added
- **PyPI publishing from CI.** A `v*` tag builds the sdist and wheel and
  uploads them to `ollama-mtop` on PyPI through Trusted Publishing (GitHub
  OIDC, `pypi` environment, no token in the repo), next to the GitHub
  release with `dist/mtop.py`. Gated on the repository variable
  `PYPI_TRUSTED` until the publisher is registered on PyPI, and refuses a
  tag that does not match `src/mtop/_version.py`. PyPI had been stuck at
  0.4.1 since August; the README no longer says the package is unpublished.
- `tools/screenshot.py` and a real screenshot in the README.

## 0.11.1 — 2026-09-14

### Fixed
- **A dead extra endpoint stalled every cycle.** `-u localhost -u dead=…`
  made each collector pass wait the full 5 s `/api/ps` timeout (plus 3 s for
  `/api/version` on the slow path), so the primary — answering in
  milliseconds — showed as STALE. Measured: 8 s per cycle. Introduced in
  0.7.0. The primary is still awaited in full; extras share one 1 s budget
  after it, and whichever has not answered keeps its request in flight
  while the cycle reuses its last answer flagged `pending: true` (or
  `models_err: "no answer within 1s"` when there is none). In-flight
  requests are not re-submitted, so nothing piles up.
- **Docker mode returned early when the container was down**, so the
  `--json` document lost `models`, `models_ok` and `endpoints` and a `-u`
  pointing at another host went dark with the container. It now behaves
  like local mode: no stats or runners, API still polled, same keys.
- `Ctrl-C` during the first `--json` / `--prometheus` sample printed a
  traceback; it now exits 130 (one-shot) or 0 (`--watch`). The endpoint
  thread pool is shut down on exit, so a hung remote no longer delays the
  process by its timeout.
- The missing log source for a manual `ollama serve` was re-probed with a
  `systemctl show` every slow cycle while LOGS was on; it is probed once per
  mode and again on the `l` toggle.
- `Collector.api_port` derived from the primary endpoint, not the raw
  `api_url` argument.

### Changed
- `endpoints[]` in `--json` carry `auth` (bool) and `tls`
  (`default` | `custom-ca` | `insecure`) per endpoint.
- `--help` description and the README layout example reflect the current
  program instead of the Docker-only 0.2.0 one; constants tidied after the
  0.11.0 split.

## 0.11.0 — 2026-09-14

### Changed
- **Package split.** The 2,500-line `__init__.py` is now `util` (subprocess,
  HTTP, Endpoint, formatting), `procfs` (bare-metal discovery and /proc
  accounting), `runner` (argv parsing, environment filter, the runner ↔
  model ↔ GPU joins), `collector` (the background thread), `ui` (curses)
  and `cli` (arguments, headless modes, entry point), next to the existing
  `container`, `gpu`, `logs` and `export`. `mtop` re-exports the public
  names, so `import mtop; mtop.Collector` and the test seams still work —
  monkeypatch the module a name is *used* in (`mtop.collector.find_ollama_pid`).
- **Only `mtop.ui` imports curses**, and `cli.main()` loads it on demand: the
  package imports and `--json` / `--prometheus` run where curses does not
  exist (Windows). Curses-only names are still reachable as `mtop.render_*`
  through a lazy hook.
- **One version source**: `src/mtop/_version.py`; pyproject declares
  `dynamic = ["version"]` and hatch reads it from there.
- `tools/bundle.py` follows relative imports between submodules (including
  ones inside functions), registers a synthetic `mtop` package so
  `from .util import run_cmd` resolves inside the single file, and embeds
  modules in dependency order. Eleven modules, one file, still stdlib only.

### Added
- `schema_version` (currently 1) as the first key of every `--json` / NDJSON
  document. It is bumped when a field changes meaning or goes away; new
  fields do not bump it.

## 0.10.0 — 2026-09-13

### Added
- **Intel GPU provider** (`IntelSysfsProvider`, Linux): i915/xe cards from
  `/sys/class/drm` (vendor 0x8086), name from pci.ids, discrete VRAM total
  from xe's `tile0/physical_vram_size_bytes`, integrated parts as unified
  memory, hwmon temperature, power from the `energy1_input` delta when the
  driver exposes no power reading, and the current GT frequency in the
  card's header line. sysfs does not expose utilization or used VRAM to an
  unprivileged user (that is what `intel_gpu_top` needs CAP_PERFMON for),
  so those read N/A and the screen says so.
- **Apple Silicon provider** (`AppleGpuProvider`, macOS): `ioreg -a -r -c
  IOAccelerator -d 1` parsed with `plistlib` — "Device Utilization %" and
  "In use system memory" from the AGX PerformanceStatistics, GPU name from
  the accelerator's `model` property (`machdep.cpu.brand_string` as the
  fallback) plus `gpu-core-count`, unified memory total from `hw.memsize`.
  No root, no `powermetrics`; temperature and power are not available
  without root and read N/A.

  Verified on an M5 Pro (20-core GPU, `AGXAcceleratorG17X`, macOS 26.6.2):
  every key the parser reads is present with the expected type, `ioreg`
  answers in ~20 ms, and `--json` reports `Apple M5 Pro (20 cores)` with
  2–18 % utilization and 400–770 MiB in use of 49152 MiB on an idle desktop.
  The test plist is trimmed from that machine's real output.

### Fixed
- Tests: the fake Engine API daemon binds its unix socket in a short `/tmp`
  directory instead of pytest's `tmp_path`. On macOS `tmp_path` lives under
  `/var/folders/…` and overflowed the 104-byte `sun_path` ("AF_UNIX path
  too long"), erroring 12 tests that pass on Linux.

### Caveat
- The Intel provider has not been run on real hardware — no Arc or Xe was
  available. It is built from the kernel sysfs ABI docs and covered by
  tests on a synthetic tree; `MTOP_SYSFS_DRM` points it at a copy of a real
  tree. Reports welcome.

## 0.9.0 — 2026-09-13

### Added
- **LOGS section** (`l` to toggle, `--logs` to start with it, `--log-lines N`):
  the tail of the server log from the container (Engine API
  `/containers/{id}/logs` or `docker logs`) or from `journalctl -u
  ollama.service` for the systemd unit. A manual `ollama serve` logs to its
  own terminal and says so. Error lines and 4xx/5xx GIN lines are colored.
- **Request stats from the GIN access log**, in the section title and in
  `--json` (`logs.requests`) and `--prometheus` (`mtop_log_requests{
  status_class}`, `mtop_log_request_latency_seconds{quantile}`): requests
  in the last 60 s by status class, top paths, p50 and max latency.
  Monitoring paths (`/api/ps`, `/api/version`, `/api/tags`, `/`) are
  counted separately so mtop's own polling does not read as traffic. Line
  timestamps come from the transport (docker `--timestamps`, journal
  `short-iso`), which carry a zone; the GIN field does not. Tokens/s is not
  in the log and stays out of scope — Ollama returns it to the caller only.
- **Sparklines** next to the CPU, MEM, GPU UTIL and VRAM bars: one sample
  per slow cycle (≥ 2 s), 240 kept, drawn with block characters between the
  bar and the right-aligned detail so they are the first thing dropped on
  a narrow terminal. Screen-only; not part of `--json`.
- `mtop.logs` module; `logs()` on both container runtimes; `run_cmd(...,
  merge_stderr=True)` because `docker logs` replays the container's stderr
  — where Ollama logs — on our stderr.

## 0.8.0 — 2026-09-13

### Added
- **`--prometheus`**: the snapshot in Prometheus text exposition format, one
  shot, exit code as `--json`. Metrics are prefixed `mtop_` and grouped by
  a second token: `mtop_up`, `mtop_api_up{endpoint}`,
  `mtop_models_loaded`, `mtop_model_{size,vram}_bytes`,
  `mtop_model_context_length`, `mtop_model_expires_seconds` (`+Inf` for
  `keep_alive -1`), `mtop_server_{cpu_percent,cpu_limit_cores,
  memory_bytes,memory_limit_bytes,processes,uptime_seconds}`,
  `mtop_runner_info{pid,model,engine,ctx,batch,flash_attn,kv_cache,gpu,…}`,
  `mtop_runner_{rss,vram,gpu_memory}_bytes`, `mtop_gpu_{info,
  utilization_percent,memory_used_bytes,memory_total_bytes,
  temperature_celsius,power_watts,gtt_*,process_memory_bytes}`. Output is
  validated against the official `prometheus_client` parser.
- **`--watch`**: keep emitting every `-i` seconds until Ctrl-C.
  `--json --watch` prints NDJSON (one compact object per line);
  `--prometheus --watch` re-renders the exposition.
- **`-o FILE`**: Prometheus output replaces the file atomically (tmp +
  rename), NDJSON is appended. `mtop --prometheus --watch -o
  /var/lib/node_exporter/textfile/mtop.prom` is therefore a complete
  exporter setup with no cron, no port and no dependency.
- Numeric twins of the display strings in `--json`: `res_stats.cpu_pct`,
  `mem_used_bytes`, `mem_limit_bytes` on every path (parsed from the docker
  CLI strings where that is the source) and a top-level `uptime_sec`.

### Changed
- `mtop.export` holds the ISO-8601 and size parsers the collector and the
  exporter share; `relative_time` now uses the same parser as the exporter.
- `--json --watch | head` exits quietly instead of printing a
  BrokenPipeError at interpreter shutdown.

## 0.7.0 — 2026-09-13

### Added
- **Several endpoints.** `-u` is repeatable, optionally labelled
  (`-u rig=http://gpu-rig:11434`). The first is the *primary* — the one the
  docker/local source, the runner match and the raw `ollama ps` refer to;
  the rest are API-only and get their own LOADED MODELS table with the
  endpoint's label and version. All endpoints are polled in parallel, so a
  dead remote costs its timeout once per cycle, not once per endpoint in
  sequence. `--json` gains an `endpoints` list; the top-level `models` /
  `models_ok` / `api_url` keep describing the primary. This is the answer to
  the mixed CUDA + ROCm host from the 0.4.0 notes: two instances, two `-u`.
- **Auth.** `-H 'Name: value'` (repeatable) adds a header to every API
  request; `OLLAMA_API_KEY` becomes `Authorization: Bearer …`, the same
  variable the ollama CLI uses; credentials in a URL
  (`https://user:pw@host`) become basic auth, which urllib does not do on
  its own. HTTP failures now read `HTTP 401 Unauthorized` on screen instead
  of a bare urllib reason.
- **TLS.** `--insecure` skips certificate verification, `--cacert FILE`
  verifies against a private CA — for Ollama behind a reverse proxy with an
  internal certificate.

## 0.6.0 — 2026-09-13

### Added
- **NVML provider** (`mtop.gpu.NvmlProvider`): NVIDIA telemetry through
  `libnvidia-ml.so.1` via ctypes — the library every driver ships and the
  one `nvidia-smi` itself calls. No process spawn per cycle, and
  `nvmlDeviceGetComputeRunningProcesses` gives host PID + bytes for every
  compute process on each card, which `nvidia-smi --query-gpu` cannot.
  `nvidia-smi` (host or in-container) stays as the fallback and is skipped
  when NVML answers, so a card is never listed twice. Unsupported readings
  (memory on GB10/Jetson, power on some parts) come out as `[N/A]`, which
  the unified-memory patch already understands.
- **Runner ↔ GPU join.** Runner PIDs from the host `/proc` walk are matched
  against NVML's per-card process list: the RUNNERS table gains a `GPU`
  column (card indices, e.g. `0,1` for a tensor-split model) and the GPU
  section lists what is on each card (`procs: qwen2.5-coder:32b (18.4G)`).
  `--json` carries `gpu` and `gpu_mem_mib` per runner and `procs` per GPU.
  Runners found through the in-container exec fallback have container-
  namespace PIDs and do not link; the column shows `—`.
- **SERVER CONFIG section**: the inference-relevant environment the server
  was started with — `OLLAMA_*`, `CUDA_VISIBLE_DEVICES`, `HIP_*`/`HSA_*`/
  `ROCR_*`, `GGML_*` — with the source named: `container` (Config.Env from
  inspect), `process` (`/proc/<pid>/environ`, same user or root), or
  `systemd` (`systemctl show -p Environment`, which covers the unit and its
  drop-ins but not `EnvironmentFile=` contents). Anything that looks like a
  key or token is masked. Toggle with `e`, hide with `--no-env`; `server` in
  `--json`.
- **Ollama version** from `/api/version` in the header.

### Verified
- RTX 5060 (local, systemd): NVML figures match `nvidia-smi`; environment
  falls back to systemd because the unit runs as another user.
- DGX Spark (GB10, docker): environment from the container, NVML with
  `[N/A]` memory patched from `/proc/meminfo`.

## 0.5.0 — 2026-09-13

### Added
- **Docker Engine API over a socket** (`mtop.container.DockerApi`, stdlib
  `http.client` on `AF_UNIX`). mtop no longer needs the `docker` binary: it
  talks to `/var/run/docker.sock`, a rootless `$XDG_RUNTIME_DIR/docker.sock`,
  or a Podman socket (`$XDG_RUNTIME_DIR/podman/podman.sock`,
  `/run/podman/podman.sock`), and honours `DOCKER_HOST` for `unix://` and
  plain `tcp://` endpoints the way the CLI does. Inspect, stats and exec
  (`ollama ps`, the in-container cmdline fallback, `nvidia-smi` inside the
  container) all go through it.
- **Podman support**, via the compat API on its socket or the `podman` CLI
  when no socket answers. The runtime in use is reported as `runtime` in
  `--json` (`docker-api`, `podman-api`, `docker-cli`, `podman-cli`) and in
  the footer.
- `--runtime auto|api|cli` to force one path. `auto` prefers a socket and
  falls back to whichever CLI is on PATH.
- Container stats use `stats?stream=false&one-shot=true` and compute CPU%
  from the previous sample, like the local `/proc` path. The `docker stats
  --no-stream` fork blocked ~2 s per cycle (it waits for two samples), which
  with a 1 s interval kept the collector one hiccup away from the STALE flag.
  Measured on a GB10 Spark: `--json` 0.74 s through the API (including the
  0.5 s second-sample wait) vs 1.20 s through the CLI, with matching memory
  figures. `--json` takes that second sample in docker-api mode as well.
- `inspect` now also returns the container's `Config.Env` and image;
  groundwork for showing the effective `OLLAMA_*` configuration.
- `workflow_dispatch` on the CI workflow, so a release can be re-run by hand.

### Changed
- `NvidiaSmiProvider` takes a list of `(label, runner)` attempts instead of
  argv prefixes, so the in-container probe works through whichever runtime is
  active rather than assuming a `docker` binary.
- `docker` mode keeps its name in `--json` (`mode: "docker"`) even when the
  runtime is Podman; the distinction lives in `runtime`.

### Verified
- DGX Spark (GB10, Ollama 0.33.2 in docker): API and CLI paths side by side,
  the raw `ollama ps` toggle through an API exec, and mtop itself running in a
  `python:3.12-slim` container with only the socket bind-mounted — no docker
  CLI, no host PID namespace — falling back to the in-container cmdline exec
  for runner discovery.

## 0.4.2 — 2026-09-13

### Fixed
- **`--json` in local mode always reported `cpu: "0.00%"`.** Process CPU% is a
  delta between two `/proc` samples and a one-shot run took one. It now takes
  a second sample 0.5 s later; docker mode is unaffected (`docker stats`
  samples internally) and does not pay the extra wait.
- **`keep_alive: -1` rendered as `106394d left`.** Ollama schedules the expiry
  ~292 years out and `ollama ps` prints `Forever`; mtop now says `forever`.
  Go's zero time (`0001-01-01`) renders as `never` instead of `739871d ago`.
- **Runner argv from the Ollama engine was only half parsed.** Current builds
  spell the KV cache dtype as one `--kv-cache-type` flag rather than
  `-ctk`/`-ctv`, so the KV column was empty on every new-engine runner.
  `--threads`, `--ollama-engine` and `--multiuser-cache` are recognised too;
  they show up as `thr:N`, `ollama-engine` and `multiuser` in the flags column.
  0.33 also replaced `--direct-io` with `--load-mode dio`; both render as
  `O_DIRECT`, other load modes as `load:<mode>`.
- **`o` (raw `ollama ps`) in local mode ignored `-u`.** The CLI reads
  `$OLLAMA_HOST`; the subprocess now gets the API URL mtop was pointed at, so
  a second instance on another port lists its own models.
- **`$http_proxy` hijacked the loopback API call.** urllib proxies every host,
  including 127.0.0.1, so on a box with a corporate proxy the API came back as
  a 502 from the proxy. Loopback URLs now bypass env proxies, as Go's
  `ProxyFromEnvironment` (and therefore Ollama's own client) does.
- **`rocm-smi` total could come back as the used figure.** The lookup matched
  key substrings, and `VRAM Total Used Memory (B)` contains both `vram` and
  `total`, so whichever key the JSON emitted first won. The total lookup now
  excludes `used`. Separately, the bytes-vs-MiB heuristic is decided per card
  from the total instead of per value: a used figure under 1 GiB in a
  bytes-reporting build was misread as MiB (536870912 B became "512 GiB").
- **Two `ollama serve` processes picked one at random.** The `/proc` scan
  returned the first directory entry, which is not stable. With several
  candidates mtop now prefers the one holding the listening socket on the API
  port (when `/proc/<pid>/fd` is readable), else the oldest — the same answer
  every cycle.
- **Monochrome terminals crashed on start** (`start_color()` raises on
  TERM=dumb / vt100). Colors are skipped when the terminal has none; the
  locale is set from the environment so box-drawing and block characters
  survive a `LANG=C` shell; `curs_set` failures are ignored.
- **Header fields overlapped under ~90 columns.** The status line flowed onto
  hardcoded columns 32 and 64; it is now a left-to-right flow with a fixed gap,
  clipped before the right border, and the timestamp is dropped when the
  fields already reach it.

### Verified
- Docker mode on a DGX Spark (GB10, Ollama 0.33.2 in `ollama/ollama:latest`,
  Ubuntu 24.04 aarch64, Python 3.12): unified-memory GPU section, runner
  discovery through the container init PID on the host `/proc`, blob-to-tag
  match, raw `ollama ps` toggle, and the header at 70 columns.

### Changed
- **PROCESSOR column matches `ollama ps` exactly**: `100% GPU`, `100% CPU`,
  `45%/55% CPU/GPU`, or `Unknown`, computed from `size_vram`/`size` the way
  `cmd/cmd.go` does. The old `GPU` / `CPU+GPU` / `CPU` heuristic and the dead
  `details.processor` lookup are gone.
- Local-mode CPU budget honours the systemd unit's `CPUQuota=` (via
  `CPUQuotaPerSecUSec`) and the process's CPU affinity
  (`sched_getaffinity`) instead of the raw host core count.
- `runners[]` in `--json` gained `engine` (`ollama` | `llama`), `threads` and
  `multiuser_cache`.

### Added
- **Test suite** (`tests/`, pytest, stdlib-only fakes): runner argv for three
  Ollama vintages, blob-to-tag matching, the AMD sysfs provider against a
  synthetic `/sys/class/drm` tree (dGPU, APU, PCI-slot ordering, hotplug
  re-probe), rocm-smi 5.x/6.x JSON, nvidia-smi CSV with `[N/A]` and the
  docker-exec fallback, the GPU registry's backoff and Tegra de-dup, the
  collector's local-mode rollup and auto-mode upgrade, the renderer through a
  fake curses window, and the bundler end to end.
- **CI** (GitHub Actions): ruff + pytest on Python 3.10–3.14, a bundle job
  that builds and smoke-runs `dist/mtop.py`, and a release job that attaches
  it to the GitHub release on a `v*` tag — the file the README's curl
  one-liner has been pointing at.
- `pip install -e ".[dev]"` pulls pytest and ruff.

## 0.4.1 — 2026-08-19

### Fixed
- **VRAM bar missing on GB10 / Jetson.** `nvidia-smi` reports memory as `[N/A]`
  on unified-memory parts and the `/proc/meminfo` fallback was gated on
  `/proc/device-tree/model` matching a keyword. Where that file is absent or
  names the board differently, the gate failed and the bar silently vanished —
  the exact symptom 0.2.0 set out to fix, reintroduced by a second condition.
  The gate is gone: a card that cannot report its own memory *is* a
  unified-memory part, so system RAM is the honest answer. The device-tree
  probe is kept for discovery when `nvidia-smi` is absent entirely.
- Table rules are sized to the widest visible line instead of the sum of column
  widths. The runner flags column has an empty header, which padded with
  invisible spaces while the rule got the full width in dashes — it overhung
  the content and left the two on-screen tables with mismatched rules.

## 0.4.0 — 2026-08-18

### Fixed
- **Bare-metal MEM/CPU measured the wrong process.** Ollama runs the model in a
  separate child process, so the server found via `serve` in argv holds only the
  server itself. Measured on macOS with a 5.2 GB model resident: `ollama serve`
  reported 64 MiB while its child held 9.47 GiB — a 151x understatement. Stats
  are now rolled up over the whole process tree (`process_tree()`), on Linux via
  `/proc` and on macOS from a single `ps -ax` snapshot.
- The tree walk matches on **ppid, never on process name**. That child has been
  called `ollama_llama_server`, then `ollama runner`, and is `llama-server` in
  current builds — any name-based heuristic silently misses it, and `ps -C
  ollama` misses it twice over because `comm` is truncated to 15 chars.
- Docker mode was never affected: `docker stats` accounts the whole cgroup, and
  the runner lives in the same one.
- CPU deltas are computed per-pid and summed only over pids present in both
  samples. Summing tree totals would report a spike the cycle a runner spawns
  (its accumulated ticks appear at once) and a clamped-to-zero dip when one
  exits.

### Added
- **`RUNNERS` section** — the effective inference config, parsed from each
  runner process's argv. `/api/ps` reports the context length and stops;
  everything Ollama negotiated between the Modelfile, the environment and its
  own heuristics exists only on that command line. Columns: PID, model, CTX,
  BATCH, FA, KV cache dtype, NGL, MEM, plus `mmproj`/`O_DIRECT` markers.
  Toggle with `r`, disable with `--no-runners`.
  Concretely: `--flash-attn on` vs `auto` is how you tell whether
  `OLLAMA_FLASH_ATTENTION=1` actually reached the server — two hosts with the
  same variable set were observed producing different flags.
- Runner discovery works in docker mode too: the container's init PID comes
  from the existing `docker inspect` call and its tree is walked on the host
  `/proc` (same kernel, no exec). Falls back to a single `docker exec` reading
  every cmdline in the container's PID namespace, at the cost of per-runner RSS
  — for when mtop is itself containerized without the host PID namespace.
- **VRAM and HOST are separate columns**, because they measure different things.
  VRAM is Ollama's `size_vram` for the matched model; HOST is the runner
  process's resident set. They converge on CPU inference and diverge on
  accelerators: weights allocated through CUDA/ROCm/Metal are not charged to the
  process, so a GB10 Spark holding an 82 GB model reports ~7.5 GiB of host RSS
  while `/proc/meminfo` — and therefore mtop's unified-memory GPU section — sees
  the full allocation. The gap between the columns is the device-memory
  footprint. Collapsing both into one `MEM` column, as the first cut did, made
  the same header mean host RSS on a Spark and near-total footprint on Metal.
- Blob-to-tag mapping is best effort and says so: the `--model` path carries a
  blob digest while the API exposes manifest digests, so there is no direct
  join. Matched on context length when it uniquely identifies a loaded model,
  then on a single unmatched runner facing a single unmatched model, otherwise
  the short digest is shown. A wrong tag on a monitoring screen is worse than
  no tag.
- **AMD GPU support, from sysfs.** `/sys/class/drm/card*/device` gives
  `gpu_busy_percent`, VRAM/GTT usage, hwmon temperature and power draw with no
  ROCm install, no fork per cycle, and no exposure to the `rocm-smi` JSON
  schema churn across ROCm 5.x/6.x/amd-smi. Works on a bare `amdgpu` driver and
  inside containers, where `/sys` is already bind-mounted.
- `rocm-smi` fallback for hosts where sysfs is unreadable but the ROCm
  userspace is installed. Deliberately schema-tolerant: it matches key
  substrings instead of trusting exact key names.
- **Multi-vendor GPU registry** (`mtop.gpu.GpuMonitor`). Every provider runs
  and the results are concatenated, so a host with an NVIDIA card *and* a
  Radeon shows both. Providers that return nothing are re-probed at a 30 s
  cadence rather than every cycle.
- APU detection: on integrated Radeons `mem_info_vram_total` is a BIOS carve-out
  (typically ≤ 1 GiB) and the working pool is GTT. Previously such a card would
  have rendered as "512 MiB, 900% full"; it is now reported as unified memory.
- GTT bar for discrete cards, shown only when something is actually spilled
  there — the usual first sign that a model did not fit in VRAM.
- Power draw (W) in the GPU header line, where the vendor exposes it.
- PSS-based memory accounting when `/proc/<pid>/smaps_rollup` is readable for
  every process in the tree. Runners map the same GGUF and the same
  CUDA/ROCm libraries, so summing VmRSS double-counts the shared pages. The
  MEM detail is tagged `(pss)` or `(rss)` so the number is not ambiguous.
- Header shows the runner count next to the server pid (`serve · pid 4711 +2r`).
- `tools/bundle.py` — flattens the package into a single runnable `dist/mtop.py`
  for the curl one-liner, which the module split would otherwise have broken.
  Submodules are embedded as exec'd module objects, not concatenated, so
  same-named private helpers cannot clobber each other.

### Changed
- GPU entries in `--json` gained `vendor`, `index`, and optionally `power`,
  `unified`, `gtt_used`, `gtt_total`, `sysfs`. Consumers keying on position
  alone should switch to `vendor`/`index`.
- `res_stats` in `--json` gained `procs` and `mem_kind`; the snapshot gained a
  top-level `runners` list.
- `pid` in `--json` is now populated in docker mode as well, where it is the
  container's init PID (it was always `null` before).
- The single memoized GPU probe strategy (`_gpu_mode`) is gone, along with
  `_nvidia_smi()` and `_patch_unified()`; that logic moved to `mtop/gpu.py`.

### Known limitations
- `/api/ps` does not say which device holds a model, and one Ollama server
  binds one backend — a mixed CUDA + ROCm host needs two instances on two
  ports. Correlating models with cards is deferred to multi-endpoint support.
- Windows is not yet a supported platform for `--mode local` (no `curses` in
  CPython on Windows, no `/proc`). Tracked separately.

## 0.3.0 — 2026-08-06

### Added
- **Bare-metal / local Ollama monitoring.** `--mode local` monitors an Ollama
  server running outside Docker — the official systemd `ollama.service`, or a
  manual `ollama serve`. Process CPU/MEM come from `/proc/<pid>` on Linux
  (world-readable, no root, works regardless of launch method) and from
  `ps`/`sysctl` on macOS. systemd is used only for discovery/status (active/
  activating/failed + MainPID); the numbers always come from `/proc` to avoid
  the "MemoryAccounting is off" and locale-timestamp pitfalls.
- **`--mode {auto,docker,local,api}`** (default `auto`). Auto probes Docker
  first, then a bare-metal process, else falls back to API-only — and keeps
  trying to upgrade from the api fallback each cycle, so starting mtop before
  Ollama is up self-heals. Docker is probed before /proc because a
  containerized `ollama serve` is also visible in host /proc.
- CPU-usage sampling for the local process (Δ of utime+stime ticks across
  cycles, keyed by pid so a restart resets the baseline instead of spiking).
- Header shows `ollama: ● serve · pid <N>` and a `PROCESS RESOURCES` section
  in local mode; the `o` raw-`ollama ps` toggle works here too (runs
  `ollama ps` directly instead of via `docker exec`).

### Changed
- Default source is now `auto` instead of docker-only. Docker hosts still
  resolve to docker; hosts without a container now find the local process
  instead of showing "container not found".
- `--no-docker` is now an alias for `--mode api` (unchanged behavior), but an
  explicit `--mode` wins over it.
- Internal: `docker_stats` snapshot key → `res_stats`; `render_docker_stats`
  → `render_resources` (mode-agnostic).

### Notes
- Ollama mmaps its GGUF model files, so the local process VmRSS includes
  resident mmapped model pages that also live in the page cache — the MEM bar
  can read ≈ model size. This is the honest footprint, just be aware it
  overlaps buffers/cache. On unified-memory boxes (GB10 Spark, Apple Silicon)
  the process RSS and the GPU "VRAM" measure the same physical bytes.

## 0.2.0 — 2026-07-05

### Architecture
- **Background collector thread.** All blocking I/O (`docker inspect`/`stats`/`exec`,
  `nvidia-smi`, Ollama API calls with up to 5 s timeouts) moved out of the render
  loop into a daemon collector publishing immutable snapshots. The curses loop
  polls keys at a fixed 100 ms and only draws — a hung API or slow docker daemon
  can no longer freeze the UI. Stale snapshots (> 3× interval) are flagged in the
  header.

### Fixed
- `OLLAMA_HOST` values without a scheme (`gpu-rig:11434`, `0.0.0.0:11434`) —
  valid for Ollama itself — crashed urllib. Now normalized to `http://`.
- Unified-memory platforms (GB10 Spark, Jetson/Orin) where `nvidia-smi` exists
  but reports memory as `[N/A]`: the VRAM bar silently vanished. Memory is now
  patched from `/proc/meminfo` while numeric util/temp from `nvidia-smi` is kept.
- CPU bar normalized against the container's effective CPU limit
  (`--cpus` / quota via `HostConfig`) instead of the host core count.
- `GPU_REFRESH`/`STATS_REFRESH` caps were frozen at startup; runtime `+`/`-`
  interval changes now propagate to the slow-path cadence.
- Detail strings (CPU %, MEM usage, VRAM MiB) were drawn at hardcoded columns
  (x=60/62) and overlapped bars on terminals < ~80 cols; now right-aligned to
  the frame and dropped cleanly when there is no room.
- Dead install paths in README: curl one-liner pointed at a nonexistent `main`
  branch; `python -m mtop` claimed to work without install (src-layout).
- Redundant `nodelay(True)` (overridden by `timeout()`) removed.

### Added
- `--json` — one-shot snapshot as JSON on stdout, exit code 1 on unhealthy.
  For cron, Prometheus textfile collectors, Ansible facts.
- `--no-docker` — API-only mode for remote Ollama instances; skips all local
  docker calls instead of mixing remote models with local container stats.
- `o` key — toggle the raw `ollama ps` section (default off; it duplicated
  `/api/ps` at the cost of a `docker exec` per refresh).
- GPU probe strategy memoization (host vs `docker exec` vs unified) — no more
  re-forking failed `nvidia-smi` probes every cycle on GPU-less boxes; memo
  resets on failure so driver restarts are picked up.

### Internal
- Type hints unified on `X | None` (3.10+ baseline), `typing.Optional` dropped.
- `[tool.ruff]` config added (line-length 100, py310).

## 0.1.0

Initial release.
