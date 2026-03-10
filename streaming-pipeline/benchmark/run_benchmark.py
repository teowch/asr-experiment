"""Run benchmark combinations defined in JSON against one or more WAV samples.

High-level flow:
1) Load combinations from ``feature_combinations.json`` (or another ``--config-file``).
2) Filter those combinations with ``--config-id`` / ``--config-index`` if requested.
3) Reuse one WhisperLiveKit process for consecutive combinations that share the same WLK config.
4) For each selected combination, start ``server.py``, stream each WAV sample, and score the output.
5) Persist incremental JSON after each combination and a final summary at the end.

The file is intentionally self-contained so the benchmark execution path can be understood
without jumping across multiple modules.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import websockets


BENCHMARK_DIR = Path(__file__).resolve().parent
PIPELINE_DIR = BENCHMARK_DIR.parent
REPO_ROOT = PIPELINE_DIR.parent
WLK_UP_SCRIPT = PIPELINE_DIR / "wlk-up.sh"

DEFAULT_OUTPUT_DIR = BENCHMARK_DIR / "results"
DEFAULT_OUTPUT_FILE = "results.json"

DEFAULT_REFERENCES = BENCHMARK_DIR / "expected.json"
DEFAULT_SAMPLES_DIR = PIPELINE_DIR / "samples"

DEFAULT_CONFIG_DIR = BENCHMARK_DIR / "cfgs"
DEFAULT_CONFIG_FILE = DEFAULT_CONFIG_DIR / "feature_combinations.json"

if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))
if str(BENCHMARK_DIR) not in sys.path:
    sys.path.insert(0, str(BENCHMARK_DIR))

from audio import stream_wav_file
from wer import score_sample


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for benchmark execution.

    The important selection controls are:
    - ``--config-file``: choose the JSON file that defines combinations.
    - ``--config-id`` / ``--combo``: run one or more combinations by id.
    - ``--config-index``: run one or more combinations by 0-based position in the JSON file.
    - ``--sample``: run one or more specific WAV files from ``--samples-dir``.
    """
    parser = argparse.ArgumentParser(description="Run sequential ASR benchmark combinations")
    parser.add_argument(
        "--wlk-launch-mode",
        default="auto",
        choices=["auto", "script", "direct"],
        help="How to start WhisperLiveKit: use wlk-up.sh, direct command, or auto-fallback",
    )
    parser.add_argument(
        "--wlk-script",
        default=str(WLK_UP_SCRIPT),
        help="Path to wlk-up.sh script used in script/auto mode",
    )
    parser.add_argument(
        "--wsl-distro",
        default="Ubuntu",
        help="WSL distro used to execute wlk-up.sh on Windows hosts",
    )
    parser.add_argument(
        "--wlk-command",
        default="wlk",
        help='Direct WhisperLiveKit command (used in direct mode, or auto fallback): e.g. "wlk"',
    )
    parser.add_argument(
        "--wlk-container-prefix",
        default="wlk-bench",
        help="Container name prefix used in script mode; full name is prefix + WLK variant hash",
    )
    parser.add_argument(
        "--python-bin",
        default=sys.executable,
        help="Python executable used to start server.py",
    )
    parser.add_argument("--samples-dir", default=str(DEFAULT_SAMPLES_DIR))
    parser.add_argument("--reference-file", default=str(DEFAULT_REFERENCES))
    parser.add_argument(
        "--output",
        "--results-output",
        dest="output",
        default=DEFAULT_OUTPUT_FILE,
        help="Benchmark results file name under the default results directory",
    )
    parser.add_argument(
        "--config-file",
        default=DEFAULT_CONFIG_FILE.name,
        help="Benchmark config file name under the default config directory",
    )
    parser.add_argument(
        "--startup-timeout",
        type=float,
        default=180.0,
        help="Max seconds to wait for server TCP port",
    )
    parser.add_argument(
        "--wlk-ready-timeout",
        type=float,
        default=1800.0,
        help="Max seconds to wait until WLK websocket is ready (download/load included)",
    )
    parser.add_argument(
        "--combo",
        "--config-id",
        action="append",
        dest="combos",
        help="Run only this config id from the JSON file (repeatable)",
    )
    parser.add_argument(
        "--config-index",
        action="append",
        dest="config_indexes",
        type=int,
        help="Run only this 0-based config index from the JSON file (repeatable)",
    )
    parser.add_argument(
        "--sample",
        action="append",
        dest="samples",
        help="Run only this WAV file name from samples-dir (repeatable)",
    )
    reset_group = parser.add_mutually_exclusive_group()
    reset_group.add_argument(
        "--send-reset",
        dest="send_reset",
        action="store_true",
        help='Send {"type":"reset"} before streaming each sample (default)',
    )
    reset_group.add_argument(
        "--no-send-reset",
        dest="send_reset",
        action="store_false",
        help='Do not send {"type":"reset"} before streaming each sample',
    )
    parser.set_defaults(send_reset=True)
    return parser.parse_args()


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def split_command(command: str) -> list[str]:
    """Split command string into argv tokens with platform-aware behavior."""
    return shlex.split(command, posix=(os.name != "nt"))


def format_command(argv: list[str]) -> str:
    """Format an argv list as a shell-safe command string for console output."""
    return shlex.join([str(part) for part in argv])


def wlk_script_env() -> dict[str, str]:
    """Subprocess env for wlk-up.sh without inherited desktop Docker context."""
    env = dict(os.environ)
    env.pop("DOCKER_CONTEXT", None)
    env["DOCKER_CONFIG"] = env.get("DOCKER_CONFIG_WSL", "/tmp/docker-config-wsl")
    env.pop("DOCKER_TLS_VERIFY", None)
    env.pop("DOCKER_CERT_PATH", None)
    env.pop("DOCKER_API_VERSION", None)
    env["DOCKER_HOST"] = env.get("DOCKER_HOST_WSL", "unix:///var/run/docker.sock")
    return env


def path_to_wsl(path: Path) -> str:
    """Convert Windows absolute path to /mnt/<drive>/... for WSL commands."""
    p = str(path.resolve())
    if os.name != "nt":
        return p
    if len(p) >= 2 and p[1] == ":":
        drive = p[0].lower()
        tail = p[2:].replace("\\", "/")
        if tail.startswith("/"):
            tail = tail[1:]
        return f"/mnt/{drive}/{tail}"
    return p.replace("\\", "/")


def to_reference_text(value: Any) -> Optional[str]:
    """Normalize reference payload into plain text."""
    if isinstance(value, str):
        text = value.strip()
        return text or None
    if isinstance(value, list):
        parts = [str(x).strip() for x in value if str(x).strip()]
        if parts:
            return " ".join(parts)
    if isinstance(value, dict):
        if "reference" in value:
            return to_reference_text(value["reference"])
        if "transcription" in value:
            return to_reference_text(value["transcription"])
    return None


def load_references(path: Path) -> dict[str, str]:
    """Load expected transcripts from JSON.

    Uses "__default__" when only top-level "transcription" is provided.
    """
    if not path.exists():
        return {}

    data = json.loads(path.read_text(encoding="utf-8"))
    refs: dict[str, str] = {}

    if isinstance(data, dict):
        if isinstance(data.get("samples"), dict):
            for name, value in data["samples"].items():
                text = to_reference_text(value)
                if text:
                    refs[str(name)] = text
        elif "transcription" in data:
            text = to_reference_text(data["transcription"])
            if text:
                refs["__default__"] = text
        else:
            for name, value in data.items():
                text = to_reference_text(value)
                if text:
                    refs[str(name)] = text
    return refs


def load_benchmark_config(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Load benchmark metadata and combinations from JSON.

    Supported shapes:
    - object with ``varying_arguments`` and ``benchmark_combinations``
    - object with ``varying_arguments`` and ``combinations``
    - bare array of combinations
    """
    if not path.exists():
        raise FileNotFoundError(f"Benchmark config not found: {path}")

    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return {}, data
    if not isinstance(data, dict):
        raise ValueError(f"Benchmark config must be a JSON object or array: {path}")

    varying = data.get("varying_arguments", {})
    combos = data.get("benchmark_combinations", data.get("combinations"))

    if not isinstance(varying, dict):
        raise ValueError(f"'varying_arguments' must be a JSON object: {path}")
    if not isinstance(combos, list):
        raise ValueError(f"'benchmark_combinations' must be a JSON array: {path}")

    for idx, combo in enumerate(combos):
        if not isinstance(combo, dict):
            raise ValueError(f"Benchmark combination at index {idx} must be an object: {path}")
        if not combo.get("id"):
            raise ValueError(f"Benchmark combination at index {idx} is missing 'id': {path}")

    return varying, combos


def select_combos(
    combos: list[dict[str, Any]],
    *,
    combo_ids: Optional[list[str]],
    combo_indexes: Optional[list[int]],
) -> list[dict[str, Any]]:
    """Filter combinations by id and/or 0-based index.

    When both filters are present, the result is the intersection of both selections.
    """
    selected = list(combos)

    if combo_ids:
        wanted = {combo_id.strip() for combo_id in combo_ids}
        selected = [combo for combo in selected if str(combo.get("id")) in wanted]
        missing = sorted(wanted - {str(combo.get("id")) for combo in selected})
        if missing:
            raise SystemExit(f"Unknown combination id(s): {', '.join(missing)}")

    if combo_indexes:
        unique_indexes = sorted(set(combo_indexes))
        invalid = [idx for idx in unique_indexes if idx < 0 or idx >= len(combos)]
        if invalid:
            raise SystemExit(
                f"Invalid config index(es): {', '.join(str(idx) for idx in invalid)}. "
                f"Valid range: 0..{len(combos) - 1}"
            )

        indexed = [combos[idx] for idx in unique_indexes]
        if combo_ids:
            indexed_ids = {str(combo.get('id')) for combo in indexed}
            selected = [combo for combo in selected if str(combo.get("id")) in indexed_ids]
        else:
            selected = indexed

    return selected


def discover_samples(samples_dir: Path, only: Optional[list[str]]) -> list[Path]:
    """Discover benchmark WAV files and optionally filter by file name."""
    all_samples = sorted(samples_dir.glob("*.wav"))
    if not only:
        return all_samples

    selected = {name.lower() for name in only}
    filtered = [p for p in all_samples if p.name.lower() in selected]
    missing = sorted(selected - {p.name.lower() for p in filtered})
    if missing:
        raise FileNotFoundError(f"Sample(s) not found in {samples_dir}: {', '.join(missing)}")
    return filtered


def stable_json(value: Any) -> str:
    """Serialize JSON deterministically for hashing/keys."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def wlk_config_key(wlk_cfg: dict[str, Any]) -> str:
    """Build a stable key used to decide whether an existing WLK instance can be reused."""
    return stable_json(wlk_cfg)


def slugify(text: str) -> str:
    """Sanitize text for container/file name usage."""
    out = re.sub(r"[^a-zA-Z0-9_.-]+", "-", text.strip())
    return out.strip("-_.") or "cfg"


def wlk_variant_name(wlk_cfg: dict[str, Any], prefix: str) -> str:
    """Build a human-readable, stable name for logs and container instances."""
    base = "_".join(
        [
            str(wlk_cfg.get("model", "model")),
            str(wlk_cfg.get("backend_policy", "policy")),
            str(wlk_cfg.get("backend", "backend")),
            f"vac{int(bool(wlk_cfg.get('vac', True)))}",
            f"vad{int(bool(wlk_cfg.get('vad', True)))}",
            f"minchunksize{wlk_cfg.get('min_chunk_size', 'auto')}",
        ]
    )
    cfg_hash = hashlib.sha1(stable_json(wlk_cfg).encode("utf-8")).hexdigest()[:8]
    return slugify(f"{prefix}-{base}-{cfg_hash}")


def wait_for_tcp(
    name: str,
    host: str,
    port: int,
    timeout_s: float,
    proc: Optional[subprocess.Popen[Any]],
) -> None:
    """Wait until a TCP endpoint is reachable or the owning process exits."""
    deadline = time.monotonic() + max(timeout_s, 0.1)
    last_error = None
    while time.monotonic() < deadline:
        try:
            with socket.create_connection((host, port), timeout=1.0):
                return
        except OSError as exc:
            last_error = exc
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"{name} exited early with code {proc.returncode}")
        time.sleep(0.5)
    raise TimeoutError(f"Timed out waiting for {name} at {host}:{port} ({last_error})")


async def _probe_wlk_ws(url: str) -> None:
    async with websockets.connect(url, max_size=None):
        return


def wait_for_wlk_ready(
    host: str,
    port: int,
    timeout_s: float,
    proc: Optional[subprocess.Popen[Any]],
) -> None:
    """Wait until WLK accepts websocket connections on ``/asr``."""
    deadline = time.monotonic() + max(timeout_s, 0.1)
    ws_url = f"ws://{host}:{port}/asr"
    last_error: Optional[Exception] = None

    while time.monotonic() < deadline:
        try:
            asyncio.run(_probe_wlk_ws(ws_url))
            return
        except Exception as exc:
            last_error = exc
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"wlk exited early with code {proc.returncode}")
        time.sleep(1.0)

    raise TimeoutError(f"Timed out waiting for WLK websocket readiness at {ws_url} ({last_error})")


def stop_process(proc: Optional[subprocess.Popen[Any]], name: str, timeout_s: float = 10.0) -> None:
    """Stop subprocess gracefully and force kill if needed."""
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5.0)
    finally:
        print(f"  stopped {name} (exit={proc.returncode})")


def build_wlk_cli_args(cfg: dict[str, Any], *, force_container_host: bool = False) -> list[str]:
    """Translate one JSON ``wlk`` config block into WhisperLiveKit CLI flags."""
    host = "0.0.0.0" if force_container_host else str(cfg.get("host", "127.0.0.1"))
    args = ["--pcm-input", "--host", host, "--port", str(cfg.get("port", 8675))]

    mapping = [
        ("model", "--model"),
        ("lan", "--lan"),
        ("backend", "--backend"),
        ("backend_policy", "--backend-policy"),
        ("vac_chunk_size", "--vac-chunk-size"),
        ("min_chunk_size", "--min-chunk-size"),
        ("beams", "--beams"),
        ("buffer_trimming", "--buffer_trimming"),
        ("buffer_trimming_sec", "--buffer_trimming_sec"),
    ]
    for key, flag in mapping:
        value = cfg.get(key)
        if value is not None:
            args.extend([flag, str(value)])

    if cfg.get("vac") is False:
        args.append("--no-vac")
    if cfg.get("vad") is False:
        args.append("--no-vad")

    extra_args = cfg.get("extra_args", []) or []
    args.extend([str(x) for x in extra_args])
    return args


def build_wlk_start_command(
    args: argparse.Namespace,
    wlk_cfg: dict[str, Any],
    *,
    container_name: str,
) -> tuple[list[str], str]:
    """Build the WLK startup command and report which launcher strategy is being used.

    In script mode, ``wlk-up.sh run`` is used as an idempotent "ensure running" operation:
    it creates the named container on first use and calls ``docker start`` when that container
    already exists but is stopped.
    """
    mode = args.wlk_launch_mode
    script_path = Path(args.wlk_script)
    bash_path = shutil.which("bash")
    wsl_path = shutil.which("wsl")

    if mode in {"auto", "script"} and script_path.exists():
        script_args = [
            "--container-name",
            container_name,
            *build_wlk_cli_args(wlk_cfg, force_container_host=True),
        ]
        if os.name == "nt" and wsl_path:
            return [
                "wsl",
                "-d",
                str(args.wsl_distro),
                "--",
                "bash",
                path_to_wsl(script_path),
                "run",
                *script_args,
            ], "wlk-up.sh-wsl"
        if bash_path:
            return [bash_path, str(script_path), "run", *script_args], "wlk-up.sh"

    if mode == "script":
        raise RuntimeError(
            "wlk-up.sh mode requested but unavailable "
            f"(script={script_path.exists()} bash={bool(bash_path)} wsl={bool(wsl_path)})"
        )

    direct_args = build_wlk_cli_args(wlk_cfg, force_container_host=False)
    return [*split_command(args.wlk_command), *direct_args], "direct"


def build_docker_control_command(
    args: argparse.Namespace,
    docker_args: list[str],
) -> list[str]:
    """Build a docker CLI command using the same WSL/native strategy as wlk-up.sh."""
    docker_bin = "docker"
    if os.name == "nt":
        wsl_path = shutil.which("wsl")
        if wsl_path:
            return ["wsl", "-d", str(args.wsl_distro), "--", docker_bin, *docker_args]
    return [docker_bin, *docker_args]


def inspect_container_state(args: argparse.Namespace, container_name: str) -> Optional[bool]:
    """Return container running state.

    Returns:
    - True: container exists and is running
    - False: container exists and is stopped
    - None: container does not exist or state could not be determined
    """
    inspect_exists_cmd = build_docker_control_command(args, ["container", "inspect", container_name])
    exists = subprocess.run(
        inspect_exists_cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=wlk_script_env(),
        check=False,
    )
    if exists.returncode != 0:
        return None

    inspect_running_cmd = build_docker_control_command(
        args,
        ["inspect", "-f", "{{.State.Running}}", container_name],
    )
    result = subprocess.run(
        inspect_running_cmd,
        capture_output=True,
        text=True,
        env=wlk_script_env(),
        check=False,
    )
    if result.returncode != 0:
        return None
    return result.stdout.strip().lower() == "true"


def describe_script_mode_docker_command(
    args: argparse.Namespace,
    wlk_cfg: dict[str, Any],
    *,
    container_name: str,
) -> Optional[str]:
    """Describe the docker command that wlk-up.sh is expected to execute."""
    state = inspect_container_state(args, container_name)
    if state is True:
        return None
    if state is False:
        return format_command(["docker", "start", "-a", container_name])

    port = str(wlk_cfg.get("port", 8675))
    docker_run = [
        "docker",
        "run",
        "--name",
        container_name,
        "-p",
        f"{port}:{port}",
        "wlk",
        *build_wlk_cli_args(wlk_cfg, force_container_host=True),
    ]
    return format_command(docker_run)


def stop_wlk_instance(ctx: Optional[dict[str, Any]], args: argparse.Namespace) -> None:
    """Stop the current WLK instance, including container cleanup when needed."""
    if not ctx:
        return

    launcher = str(ctx.get("launcher", ""))
    proc = ctx.get("proc")
    container_name = ctx.get("container_name")
    log_path = Path(str(ctx.get("log_path", BENCHMARK_DIR / "wlk-stop.log")))

    # First try process-level stop for direct subprocess launches.
    stop_process(proc, "wlk")

    # In script/docker mode, ensure container is stopped too.
    if launcher in {"wlk-up.sh", "wlk-up.sh-wsl"} and container_name:
        script_path = Path(args.wlk_script)
        bash_path = shutil.which("bash")
        wsl_path = shutil.which("wsl")
        stop_cmd: Optional[list[str]] = None
        if script_path.exists():
            if launcher == "wlk-up.sh-wsl" and os.name == "nt" and wsl_path:
                stop_cmd = [
                    "wsl",
                    "-d",
                    str(args.wsl_distro),
                    "--",
                    "bash",
                    path_to_wsl(script_path),
                    "stop",
                    str(container_name),
                ]
            elif bash_path:
                stop_cmd = [bash_path, str(script_path), "stop", str(container_name)]

        if stop_cmd:
            with open(log_path, "a", encoding="utf-8") as wlk_log:
                subprocess.run(
                    stop_cmd,
                    cwd=str(REPO_ROOT),
                    stdout=wlk_log,
                    stderr=subprocess.STDOUT,
                    env=wlk_script_env(),
                    check=False,
                )


def start_wlk_instance(
    args: argparse.Namespace,
    wlk_cfg: dict[str, Any],
    *,
    logs_dir: Path,
    variant_name: str,
) -> dict[str, Any]:
    """Start WLK for one config variant.

    In ``auto`` mode, this first tries the helper script and can fall back to a direct command.
    The returned context is reused by later combinations until the WLK config changes.
    """
    container_name = variant_name
    log_path = logs_dir / f"{variant_name}.wlk.log"

    wlk_cmd, launcher = build_wlk_start_command(
        args,
        wlk_cfg,
        container_name=container_name,
    )
    attempts: list[tuple[str, list[str]]] = [(launcher, wlk_cmd)]
    if args.wlk_launch_mode == "auto" and launcher == "wlk-up.sh":
        direct_cmd = [*split_command(args.wlk_command), *build_wlk_cli_args(wlk_cfg, force_container_host=False)]
        attempts.append(("direct-fallback", direct_cmd))

    last_error: Optional[Exception] = None
    used_proc: Optional[subprocess.Popen[Any]] = None
    used_launcher = ""
    used_cmd: list[str] = []

    for attempt_launcher, attempt_cmd in attempts:
        print(f"  WLK start attempt: launcher={attempt_launcher} variant={variant_name}")
        if attempt_launcher in {"wlk-up.sh", "wlk-up.sh-wsl"}:
            docker_cmd = describe_script_mode_docker_command(
                args,
                wlk_cfg,
                container_name=container_name,
            )
            if docker_cmd:
                print(f"  docker cli: {docker_cmd}")
            else:
                print(f"  docker cli: container {container_name} already running")
        else:
            print(f"  WLK cli: {format_command(attempt_cmd)}")
        with open(log_path, "a", encoding="utf-8") as wlk_log:
            wlk_log.write(f"\n=== attempt launcher={attempt_launcher} time={utc_now_iso()} ===\n")
            attempt_env = wlk_script_env() if attempt_launcher in {"wlk-up.sh", "wlk-up.sh-wsl"} else None
            wlk_proc = subprocess.Popen(
                attempt_cmd,
                cwd=str(REPO_ROOT),
                stdout=wlk_log,
                stderr=subprocess.STDOUT,
                env=attempt_env,
            )
        try:
            host = str(wlk_cfg.get("host", "127.0.0.1"))
            port = int(wlk_cfg.get("port", 8675))
            wait_for_tcp("wlk", host, port, args.wlk_ready_timeout, wlk_proc)
            wait_for_wlk_ready(host, port, args.wlk_ready_timeout, wlk_proc)
            used_proc = wlk_proc
            used_launcher = attempt_launcher
            used_cmd = attempt_cmd
            last_error = None
            print(f"  WLK ready: launcher={attempt_launcher} variant={variant_name}")
            break
        except Exception as exc:
            last_error = exc
            print(f"  WLK attempt failed: launcher={attempt_launcher} error={exc}")
            stop_process(wlk_proc, f"wlk[{attempt_launcher}]")

    if last_error is not None:
        raise last_error

    return {
        "key": wlk_config_key(wlk_cfg),
        "cfg": dict(wlk_cfg),
        "variant_name": variant_name,
        "container_name": container_name,
        "launcher": used_launcher,
        "command": used_cmd,
        "attempts": [{"launcher": name, "argv": cmd} for name, cmd in attempts],
        "proc": used_proc,
        "log_path": str(log_path),
    }


def build_server_command(
    python_bin: str,
    server_cfg: dict[str, Any],
    wlk_cfg: dict[str, Any],
) -> list[str]:
    """Build the bridge server command line from the selected combo settings."""
    host = str(server_cfg.get("host", "127.0.0.1"))
    port = int(server_cfg.get("port", 8080))
    wlk_host = str(wlk_cfg.get("host", "127.0.0.1"))
    wlk_port = int(wlk_cfg.get("port", 8675))
    wlk_url = f"ws://{wlk_host}:{wlk_port}/asr"

    cmd = [
        python_bin,
        str(PIPELINE_DIR / "server.py"),
        "--host",
        host,
        "--port",
        str(port),
        "--wlk-url",
        wlk_url,
        "--log-level",
        str(server_cfg.get("log_level", "warning")),
        "--ns-level",
        str(server_cfg.get("ns_level", 2)),
        "--vad-level",
        str(server_cfg.get("vad_level", 2)),
    ]
    if not server_cfg.get("enable_apm", True):
        cmd.append("--disable-apm")
    return cmd


def aggregate_scores(sample_results: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate WER statistics across all samples that had a reference transcript."""
    scored = [s for s in sample_results if s.get("score") is not None]
    wers = [float(s["score"]["wer"]) for s in scored]

    if not scored:
        return {
            "scored_samples": 0,
            "avg_wer": None,
            "median_wer": None,
            "total_insertions": 0,
            "total_deletions": 0,
            "total_substitutions": 0,
        }

    sorted_wers = sorted(wers)
    middle = len(sorted_wers) // 2
    if len(sorted_wers) % 2 == 0:
        median = (sorted_wers[middle - 1] + sorted_wers[middle]) / 2.0
    else:
        median = sorted_wers[middle]

    return {
        "scored_samples": len(scored),
        "avg_wer": sum(wers) / len(wers),
        "median_wer": median,
        "total_insertions": int(sum(s["score"]["insertions"] for s in scored)),
        "total_deletions": int(sum(s["score"]["deletions"] for s in scored)),
        "total_substitutions": int(sum(s["score"]["substitutions"] for s in scored)),
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON payload to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def run_combo(
    combo: dict[str, Any],
    *,
    args: argparse.Namespace,
    samples: list[Path],
    references: dict[str, str],
    logs_dir: Path,
    wlk_ctx: dict[str, Any],
) -> dict[str, Any]:
    """Run one benchmark combination while assuming the matching WLK instance is already up.

    The combination is split into three logical sections:
    - ``wlk``: determines which long-lived WhisperLiveKit instance to talk to
    - ``server``: controls the bridge server process for this run
    - ``audio``: controls how WAV files are streamed to the server
    """
    combo_id = str(combo["id"])
    wlk_cfg = dict(combo.get("wlk", {}))
    server_cfg = dict(combo.get("server", {}))
    audio_cfg = dict(combo.get("audio", {}))

    combo_started = time.perf_counter()
    server_proc = None
    server_log_file = logs_dir / f"{combo_id}.server.log"

    result: dict[str, Any] = {
        "id": combo_id,
        "description": combo.get("description", ""),
        "features": combo,
        "status": "failed",
        "commands": {
            "wlk": {
                "launcher": wlk_ctx.get("launcher"),
                "argv": wlk_ctx.get("command"),
                "attempts": wlk_ctx.get("attempts", []),
                "variant_name": wlk_ctx.get("variant_name"),
                "container_name": wlk_ctx.get("container_name"),
            }
        },
        "logs": {
            "wlk": str(wlk_ctx.get("log_path")),
            "server": str(server_log_file),
        },
        "samples": [],
        "aggregate": {},
    }

    with open(server_log_file, "w", encoding="utf-8") as server_log:
        try:
            server_cmd = build_server_command(args.python_bin, server_cfg, wlk_cfg)
            result["commands"]["server"] = server_cmd
            server_proc = subprocess.Popen(
                server_cmd,
                cwd=str(PIPELINE_DIR),
                stdout=server_log,
                stderr=subprocess.STDOUT,
            )
            wait_for_tcp(
                "server",
                str(server_cfg.get("host", "127.0.0.1")),
                int(server_cfg.get("port", 8080)),
                args.startup_timeout,
                server_proc,
            )

            # Samples are always streamed through the bridge server; the server forwards to WLK.
            ws_url = f"ws://{server_cfg.get('host', '127.0.0.1')}:{int(server_cfg.get('port', 8080))}/asr"
            chunk_ms = int(audio_cfg.get("chunk_ms", 20))
            realtime = bool(audio_cfg.get("realtime", False))
            drain_seconds = float(audio_cfg.get("drain_seconds", 8.0))

            for sample_path in samples:
                # Each sample produces a raw hypothesis and, when a reference exists, a WER score.
                sample_result = asyncio.run(
                    stream_wav_file(
                        sample_path,
                        ws_url,
                        chunk_ms=chunk_ms,
                        realtime=realtime,
                        drain_seconds=drain_seconds,
                        send_reset=args.send_reset,
                        print_updates=False,
                        text_separator=" ",
                    )
                )
                reference = references.get(sample_path.name) or references.get("__default__")
                sample_result["reference"] = reference
                if reference:
                    sample_result["score"] = score_sample(
                        reference=reference,
                        hypothesis=sample_result["hypothesis"],
                        sample_name=sample_path.name,
                    )
                else:
                    sample_result["score"] = None
                result["samples"].append(sample_result)

            result["aggregate"] = aggregate_scores(result["samples"])
            result["status"] = "ok"
        except Exception as exc:
            result["status"] = "failed"
            result["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            stop_process(server_proc, "server")

    result["elapsed_s"] = round(time.perf_counter() - combo_started, 3)
    return result


def summarize_best_combo(results: list[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """Return combination with lowest average WER among successful runs."""
    candidates = []
    for item in results:
        if item.get("status") != "ok":
            continue
        avg_wer = item.get("aggregate", {}).get("avg_wer")
        if avg_wer is None:
            continue
        candidates.append((float(avg_wer), str(item.get("id"))))
    if not candidates:
        return None
    avg_wer, combo_id = min(candidates, key=lambda x: x[0])
    return {"id": combo_id, "avg_wer": avg_wer}


def failed_combo_payload(
    combo: dict[str, Any],
    err: Exception,
    *,
    wlk_log: str,
    logs_dir: Path,
) -> dict[str, Any]:
    """Create a result payload for failures that happen before sample execution starts."""
    combo_id = str(combo.get("id", "unknown"))
    return {
        "id": combo_id,
        "description": combo.get("description", ""),
        "features": combo,
        "status": "failed",
        "error": f"{type(err).__name__}: {err}",
        "commands": {},
        "logs": {"wlk": wlk_log, "server": str((logs_dir / f"{combo_id}.server.log").resolve())},
        "samples": [],
        "aggregate": {},
        "elapsed_s": 0.0,
    }


def main() -> None:
    """Entry point for benchmark execution and JSON reporting."""
    args = parse_args()
    output_path = Path(DEFAULT_OUTPUT_DIR) / args.output
    config_path = Path(DEFAULT_CONFIG_DIR) / args.config_file
    logs_dir = output_path.parent / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    # The JSON file is the source of truth for both the feature matrix and the run combinations.
    varying_arguments, all_combos = load_benchmark_config(config_path)
    combos = select_combos(
        all_combos,
        combo_ids=args.combos,
        combo_indexes=args.config_indexes,
    )
    if not combos:
        raise SystemExit("No benchmark combinations selected")

    samples = discover_samples(Path(args.samples_dir), args.samples)
    if not samples:
        raise SystemExit(f"No .wav files found in {args.samples_dir}")

    references = load_references(Path(args.reference_file))
    run_started = time.perf_counter()
    all_results: list[dict[str, Any]] = []
    active_wlk: Optional[dict[str, Any]] = None

    print(f"Combinations: {len(combos)}")
    print(f"Samples: {[p.name for p in samples]}")
    print(f"References loaded: {sorted(references.keys())}")
    print(f"Config file: {config_path}")

    try:
        for idx, combo in enumerate(combos, start=1):
            combo_id = str(combo.get("id"))
            print(f"[{idx}/{len(combos)}] running {combo_id}")

            cfg = dict(combo.get("wlk", {}))
            key = wlk_config_key(cfg)
            variant = wlk_variant_name(cfg, args.wlk_container_prefix)
            expected_wlk_log = str((logs_dir / f"{variant}.wlk.log").resolve())

            try:
                # Restart WLK only when the next combination needs a different WLK config.
                if active_wlk is None or str(active_wlk.get("key")) != key:
                    stop_wlk_instance(active_wlk, args)
                    active_wlk = start_wlk_instance(
                        args,
                        cfg,
                        logs_dir=logs_dir,
                        variant_name=variant,
                    )

                combo_result = run_combo(
                    combo,
                    args=args,
                    samples=samples,
                    references=references,
                    logs_dir=logs_dir,
                    wlk_ctx=active_wlk,
                )
            except Exception as exc:
                combo_result = failed_combo_payload(
                    combo,
                    exc,
                    wlk_log=expected_wlk_log,
                    logs_dir=logs_dir,
                )

            all_results.append(combo_result)

            # Persist partial results after every combination so long runs still leave useful output.
            partial_payload = {
                "created_at_utc": utc_now_iso(),
                "config_file": str(config_path),
                "feature_matrix": varying_arguments,
                "reference_file": str(Path(args.reference_file).resolve()),
                "samples_dir": str(Path(args.samples_dir).resolve()),
                "samples": [p.name for p in samples],
                "results": all_results,
                "best": summarize_best_combo(all_results),
            }
            write_json(output_path, partial_payload)
            print(f"  status={combo_result['status']} elapsed={combo_result.get('elapsed_s', 0)}s")
    finally:
        stop_wlk_instance(active_wlk, args)

    total_elapsed = round(time.perf_counter() - run_started, 3)
    final_payload = {
        "created_at_utc": utc_now_iso(),
        "total_elapsed_s": total_elapsed,
        "config_file": str(config_path),
        "feature_matrix": varying_arguments,
        "reference_file": str(Path(args.reference_file).resolve()),
        "samples_dir": str(Path(args.samples_dir).resolve()),
        "samples": [p.name for p in samples],
        "results": all_results,
        "best": summarize_best_combo(all_results),
    }
    write_json(output_path, final_payload)
    print(f"Done. Results written to {output_path}")


if __name__ == "__main__":
    main()
