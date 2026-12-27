"""
mtop.runner — the model runner's argv, the server's environment, and the
joins between runners, /api/ps models and GPUs.

Everything Ollama negotiated (flash attention, KV dtype, batch, layer split)
exists only on the runner's command line; /api/ps reports the context length
and stops. This module turns that argv into a dict and links it to what the
API and the GPU drivers know.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable
from typing import Any

from .util import to_float

ENV_PREFIXES = ("OLLAMA_", "CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES",
                "HIP_", "HSA_", "ROCR_", "GPU_DEVICE_ORDINAL", "GGML_", "LLAMA_",
                "VLLM_", "TRITON_", "TIKTOKEN_", "HF_", "TORCH_")


ENV_SECRET_MARKERS = ("KEY", "TOKEN", "SECRET", "PASSWORD", "PASS")


def inference_env(pairs: Iterable[str]) -> dict[str, str]:
    """Filter KEY=VALUE strings down to the inference-relevant ones, masked."""
    out: dict[str, str] = {}
    for kv in pairs:
        if "=" not in kv:
            continue
        k, v = kv.split("=", 1)
        if not k.startswith(ENV_PREFIXES):
            continue
        if any(m in k.upper() for m in ENV_SECRET_MARKERS) and v:
            v = "••••"
        out[k] = v
    return dict(sorted(out.items()))


RUNNER_ANCESTRY_DEPTH = 4   # GPU process -> runner hops; EngineCore is one


def link_runners_to_gpus(runners: list[dict] | None, gpus: list[dict] | None,
                         parent_of: Callable[[int], int | None] | None = None) -> None:
    """Join runner processes to cards by PID, both ways, in place.

    A runner need not hold the memory itself: vLLM's `vllm serve` spawns a
    `VLLM::EngineCore` child that owns the CUDA context, so NVML lists that
    child, not the runner. With `parent_of` (ppid lookup, host /proc), a GPU
    process that is not a runner is credited to the nearest runner among its
    ancestors.

    Each runner gains ``gpu`` (["nvidia:0", ...]) and ``gpu_mem_mib``; each
    GPU's ``procs`` entries gain ``model`` when the PID is a known runner.
    PIDs are host-namespace on both sides (NVML reports host PIDs; runner PIDs
    come from the host /proc walk), so a runner discovered through the
    in-container exec fallback — container-namespace PIDs — does not link.
    """
    if not runners or not gpus:
        return
    by_pid = {r["pid"]: r for r in runners if r.get("pid")}
    for r in by_pid.values():
        r.pop("gpu", None)
        r.pop("gpu_mem_mib", None)

    def owner(pid: int | None) -> dict | None:
        for _ in range(RUNNER_ANCESTRY_DEPTH + 1):
            if pid is None or pid <= 1:
                return None
            if pid in by_pid:
                return by_pid[pid]
            if parent_of is None:
                return None
            pid = parent_of(pid)
        return None

    for g in gpus:
        for proc in g.get("procs") or []:
            r = owner(proc.get("pid"))
            if r is None:
                proc.pop("model", None)
                continue
            proc["model"] = r.get("model_name") or r.get("digest", "")[:12]
            tag = f"{g.get('vendor', '?')}:{g.get('index', '?')}"
            if tag not in r.get("gpu", []):
                r.setdefault("gpu", []).append(tag)
            if proc.get("mem_mib"):
                r["gpu_mem_mib"] = r.get("gpu_mem_mib", 0) + proc["mem_mib"]


# Every name this process has shipped under. Kept as a hint for the *display*
# only — tree membership is decided by ppid, never by these (see process_tree).
RUNNER_BASENAMES = {"llama-server", "ollama_llama_server", "ollama-runner"}


# argv flag -> (key, takes_value). Long and short spellings both appear
# depending on the llama.cpp vintage Ollama vendored.
_RUNNER_FLAGS: dict[str, tuple[str, bool]] = {
    "--model": ("model", True), "-m": ("model", True),
    "--ctx-size": ("ctx", True), "-c": ("ctx", True),
    "--batch-size": ("batch", True), "-b": ("batch", True),
    "--ubatch-size": ("ubatch", True), "-ub": ("ubatch", True),
    "--parallel": ("parallel", True), "-np": ("parallel", True),
    "--n-gpu-layers": ("ngl", True), "--gpu-layers": ("ngl", True),
    "-ngl": ("ngl", True),
    "--cache-type-k": ("kv_k", True), "-ctk": ("kv_k", True),
    "--cache-type-v": ("kv_v", True), "-ctv": ("kv_v", True),
    "--kv-cache-type": ("kv", True),      # new engine: one flag for K and V
    "--threads": ("threads", True), "-t": ("threads", True),
    "--ollama-engine": ("ollama_engine", False),
    "--multiuser-cache": ("multiuser_cache", False),
    "--mmproj": ("mmproj", True),
    "--port": ("port", True),
    "--tensor-split": ("tensor_split", True), "-ts": ("tensor_split", True),
    "--main-gpu": ("main_gpu", True), "-mg": ("main_gpu", True),
    "--direct-io": ("direct_io", False),   # pre-0.33 spelling
    "--load-mode": ("load_mode", True),    # 0.33+: mmap | dio | ...
    "--no-mmap": ("no_mmap", False),
    "--context-shift": ("context_shift", False),
}


def parse_runner_argv(args: list[str]) -> dict | None:
    """Extract the effective inference config from a runner's argv.

    This is the only place the *negotiated* settings are visible. `/api/ps`
    reports the context length and nothing else; everything Ollama worked out
    between the Modelfile, the environment and its own heuristics — flash
    attention, KV cache dtype, batch sizes, layer split — exists only here.
    Notably `OLLAMA_FLASH_ATTENTION=1` shows up as `--flash-attn on` while an
    unset environment yields `--flash-attn auto`, which is how you tell whether
    the variable actually reached the server.
    """
    if not args:
        return None
    base = os.path.basename(args[0])
    if base not in RUNNER_BASENAMES and not (
            base == "ollama" and "runner" in args[1:]):
        return None

    out: dict[str, Any] = {}
    i = 1
    while i < len(args):
        spec = _RUNNER_FLAGS.get(args[i])
        if spec is None:
            # --flash-attn takes an optional value: 'on'/'off'/'auto' in recent
            # builds, bare (implying on) in older ones.
            if args[i] in ("--flash-attn", "-fa"):
                nxt = args[i + 1] if i + 1 < len(args) else None
                if nxt and not nxt.startswith("-"):
                    out["flash_attn"] = nxt
                    i += 2
                    continue
                out["flash_attn"] = "on"
            i += 1
            continue
        key, takes_value = spec
        if not takes_value:
            out[key] = True
            i += 1
            continue
        if i + 1 < len(args):
            out[key] = args[i + 1]
        i += 2

    # The Ollama engine spells the KV cache dtype as one flag; fold it into
    # the K/V pair the renderer already understands.
    kv = out.pop("kv", None)
    if kv is not None:
        out.setdefault("kv_k", kv)
        out.setdefault("kv_v", kv)
    out["engine"] = "ollama" if out.pop("ollama_engine", False) else "llama"

    model = out.get("model", "")
    digest = ""
    if model:
        stem = os.path.basename(str(model))
        if stem.startswith("sha256-"):
            digest = stem[len("sha256-"):]
    out["digest"] = digest
    return out


def _claim(runner: dict, model: dict) -> None:
    """Copy the API's view of a matched model onto its runner.

    `size_vram` matters most: on accelerator-backed hosts the weights are device
    allocations that never appear in the runner's VmRSS. On a GB10 Spark an 82 GB
    model shows a 7.5 GiB RSS — the bytes come out of the same unified pool
    (/proc/meminfo sees them) but are not charged to the process.
    """
    runner["model_name"] = model.get("name", "")
    runner["vram"] = model.get("size_vram")
    runner["model_size"] = model.get("size")


def match_runners_to_models(runners: list[dict], models: list[dict]) -> None:
    """Best-effort blob -> tag mapping, mutating `runners` in place.

    The `--model` path is a blob digest; `/api/tags` and `/api/ps` expose the
    *manifest* digest, so there is no direct join. Two honest heuristics, in
    order, and a shortened digest when neither is conclusive — a wrong tag on a
    monitoring screen is worse than no tag:

    1. context length, when it uniquely identifies one loaded model;
    2. one unmatched runner left facing one unmatched model.
    """
    unclaimed = list(models)
    for r in runners:
        ctx = to_float(r.get("ctx"))
        if ctx is None:
            continue
        hits = [m for m in unclaimed if to_float(m.get("context_length")) == ctx]
        if len(hits) == 1:
            _claim(r, hits[0])
            unclaimed.remove(hits[0])
    rest = [r for r in runners if not r.get("model_name")]
    if len(rest) == 1 and len(unclaimed) == 1:
        _claim(rest[0], unclaimed[0])


def match_vllm_runners_to_models(runners: list[dict], models: list[dict]) -> None:
    """Join llama-swap's runners (vLLM or llama-server) to its catalog.

    Unlike Ollama's blob-digest problem, llama-swap already hands out the same
    id on both sides — the config key is both the `--served-model-name` a
    runner argv carries and the `name`/`id` the catalog lists — so this is a
    plain lookup, no context-length heuristic needed.

    A `llama-server` has no served name, only a GGUF path. llama-swap gives
    each upstream its own port (`--port ${PORT}`, the `proxy` in /running),
    so the port is the join key there; the runner then takes the catalog
    name for display.
    """
    by_name = {m.get("name"): m for m in models if m.get("name")}
    by_port = {str(m["port"]): m for m in models if m.get("port")}
    for r in runners:
        m = by_name.get(r.get("model_name"))
        if m is None and r.get("port"):
            m = by_port.get(str(r["port"]))
            if m is not None:
                r["model_name"] = m.get("name")
        if m is not None:
            r["state"] = m.get("state")
            r["ttl"] = m.get("ttl")
            r["description"] = m.get("description")


# vLLM ships as a console-script, so argv[0] is the interpreter and the
# script path (or the bare name when run from a PATH lookup) shows up one or
# two slots later — 'vllm' immediately followed by its 'serve' subcommand is
# the only reliable signature, same idea as RUNNER_BASENAMES for llama.cpp.
VLLM_BASENAMES = {"vllm"}


# argv flag -> (key, takes_value), for `vllm serve`. Unlike llama.cpp there is
# no short-flag tradition here; vLLM's CLI is long-flags-only apart from a
# handful of `-x` aliases for the most common ones.
_VLLM_FLAGS: dict[str, tuple[str, bool]] = {
    "--model": ("model", True),
    "--served-model-name": ("served_model_name", True),
    "--port": ("port", True),
    "--host": ("host", True),
    "--max-model-len": ("ctx", True),
    "--gpu-memory-utilization": ("gpu_mem_util", True),
    "--tensor-parallel-size": ("tp", True), "-tp": ("tp", True),
    "--pipeline-parallel-size": ("pp", True), "-pp": ("pp", True),
    "--dtype": ("dtype", True),
    "--quantization": ("quantization", True), "-q": ("quantization", True),
    "--kv-cache-dtype": ("kv_cache_dtype", True),
    "--trust-remote-code": ("trust_remote_code", False),
    "--enforce-eager": ("enforce_eager", False),
}


def _vllm_serve_index(args: list[str]) -> int | None:
    """Index of the model-or-flags tail right after `vllm serve`, or None.

    Handles both `vllm serve ...` (argv[0] is the script itself, e.g. run
    through `exec`) and `python .../vllm serve ...` (argv[0] is the
    interpreter, the script one slot later).
    """
    for i in (0, 1):
        if i + 1 < len(args) and os.path.basename(args[i]) in VLLM_BASENAMES \
                and args[i + 1] == "serve":
            return i + 2
    return None


def parse_vllm_argv(args: list[str]) -> dict | None:
    """Extract the effective inference config from a `vllm serve` argv.

    Mirrors `parse_runner_argv` for the llama.cpp/Ollama runner: this is the
    only place the negotiated settings (context length, GPU memory budget,
    quantization, tensor parallel degree) are visible at all — vLLM's own
    `/v1/models` says nothing beyond the served name.
    """
    start = _vllm_serve_index(args)
    if start is None:
        return None

    out: dict[str, Any] = {"engine": "vllm"}
    i = start
    if i < len(args) and not args[i].startswith("-"):
        # The positional model id, when not given via --model.
        out.setdefault("model", args[i])
        i += 1
    while i < len(args):
        spec = _VLLM_FLAGS.get(args[i])
        if spec is None:
            i += 1
            continue
        key, takes_value = spec
        if not takes_value:
            out[key] = True
            i += 1
            continue
        if i + 1 < len(args):
            out[key] = args[i + 1]
        i += 2

    out["model_name"] = out.get("served_model_name") or out.get("model", "")
    return out


# SGLang is started as `python -m sglang.launch_server ...` (argv[0] the
# interpreter, `-m`, then the module) or through a `launch_server.py` /
# `sglang serve` entry. Its flag names differ from vLLM's (--context-length,
# --mem-fraction-static, --tp-size), hence a table of its own.
SGLANG_MODULES = {"sglang.launch_server", "launch_server.py"}

_SGLANG_FLAGS: dict[str, tuple[str, bool]] = {
    "--model-path": ("model", True), "--model": ("model", True),
    "--served-model-name": ("served_model_name", True),
    "--port": ("port", True),
    "--host": ("host", True),
    "--context-length": ("ctx", True),
    "--mem-fraction-static": ("mem_fraction", True),
    "--tensor-parallel-size": ("tp", True), "--tp-size": ("tp", True), "--tp": ("tp", True),
    "--pipeline-parallel-size": ("pp", True), "--pp-size": ("pp", True),
    "--dtype": ("dtype", True),
    "--quantization": ("quantization", True),
    "--kv-cache-dtype": ("kv_cache_dtype", True),
    "--moe-runner-backend": ("moe_backend", True),
    "--attention-backend": ("attention_backend", True),
    "--speculative-algorithm": ("speculative", True),
    "--trust-remote-code": ("trust_remote_code", False),
    "--disable-cuda-graph": ("disable_cuda_graph", False),
}


def _sglang_serve_index(args: list[str]) -> int | None:
    """Index of the flags right after the SGLang entry point, or None."""
    for i in (0, 1, 2):
        if i >= len(args):
            break
        base = os.path.basename(args[i])
        if base in SGLANG_MODULES:
            return i + 1
        if base == "sglang" and i + 1 < len(args) and args[i + 1] == "serve":
            return i + 2
    return None


def parse_sglang_argv(args: list[str]) -> dict | None:
    """Extract the effective inference config from an SGLang server argv.

    The counterpart of `parse_vllm_argv`: SGLang's `/v1/models` only reports
    the served name, so the memory fraction, context length, quantization and
    MoE backend are readable here and nowhere else. Only the main process has
    this argv; its `sglang::scheduler` child owns the CUDA context and is
    credited to it by the NVML ancestry join.
    """
    start = _sglang_serve_index(args)
    if start is None:
        return None
    out: dict[str, Any] = {"engine": "sglang"}
    i = start
    while i < len(args):
        spec = _SGLANG_FLAGS.get(args[i])
        if spec is None:
            i += 1
            continue
        key, takes_value = spec
        if not takes_value:
            out[key] = True
            i += 1
            continue
        if i + 1 < len(args):
            out[key] = args[i + 1]
        i += 2
    out["model_name"] = out.get("served_model_name") or out.get("model", "")
    return out


# llama-swap runs whatever `cmd` its config names: vLLM, SGLang and
# llama-server are parsed in full above, anything else (a custom wrapper like
# basal-serve) still shows up as a runner from its direct-child position,
# with only the flags most servers agree on.
HELPER_BASENAMES = {"nvidia-smi"}    # llama-swap's own GPU poller
_INTERPRETERS = ("python", "bash", "sh", "env", "node", "uv")

_GENERIC_FLAGS: dict[str, tuple[str, bool]] = {
    "--model": ("model", True), "--model-path": ("model", True),
    "--served-model-name": ("served_model_name", True), "--name": ("served_model_name", True),
    "--port": ("port", True),
    "--max-model-len": ("ctx", True), "--context-length": ("ctx", True),
    "--ctx-size": ("ctx", True),
}


def parse_generic_argv(args: list[str]) -> dict | None:
    """A llama-swap upstream that is neither vLLM nor llama-server.

    ``engine`` is the program's name: the script after an interpreter
    (`python /path/basal-serve ...` -> basal-serve, `python -m sglang.launch_server`
    -> sglang.launch_server). Returns None for llama-swap's helpers.
    """
    if not args:
        return None
    i = 0
    base = os.path.basename(args[0])
    while base.startswith(_INTERPRETERS) and i + 1 < len(args):
        nxt = args[i + 1]
        if nxt == "-m" and i + 2 < len(args):
            i, base = i + 2, args[i + 2]
            break
        if nxt.startswith("-"):
            break
        i, base = i + 1, os.path.basename(nxt)
    if base in HELPER_BASENAMES:
        return None
    out: dict[str, Any] = {"engine": base}
    i += 1
    while i < len(args):
        spec = _GENERIC_FLAGS.get(args[i])
        if spec is not None and i + 1 < len(args):
            out[spec[0]] = args[i + 1]
            i += 2
            continue
        i += 1
    out["model_name"] = out.get("served_model_name") or out.get("model", "")
    return out


def processor_label(size: int | float | None, size_vram: int | float | None) -> str:
    """The PROCESSOR column exactly as `ollama ps` computes it (cmd/cmd.go)."""
    size = size or 0
    size_vram = size_vram or 0
    if size_vram == 0:
        return "100% CPU"
    if size_vram == size:
        return "100% GPU"
    if size_vram > size or size == 0:
        return "Unknown"
    cpu = round((size - size_vram) / size * 100)
    return f"{cpu}%/{100 - cpu}% CPU/GPU"
