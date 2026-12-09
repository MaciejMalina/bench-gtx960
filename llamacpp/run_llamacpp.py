#!/usr/bin/env python3
"""Benchmark runner for llama.cpp in Docker (standard library only, Python 3.9+)."""

from __future__ import annotations

import argparse
import csv
import dataclasses
import io
import json
import os
import pathlib
import shlex
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Sequence, Tuple

DEFAULT_IMAGE = "llamacpp-bench"
DEFAULT_OUT = "."
DEFAULT_CTX = 4096
DEFAULT_MODE = "all"

BENCH_TIMEOUT_S = 900
SERVER_START_TIMEOUT_S = 300
SERVER_REQUEST_TIMEOUT_S = 900
SERVER_POLL_INTERVAL_S = 1.0
SERVER_PORT = 8089
DOCKER_RM_TIMEOUT_S = 30

LOW_RAM_THRESHOLD_MIB = 1500
BENCH_PROMPT_TOKENS = 512
BENCH_GEN_TOKENS = 128
BENCH_REPS = 2
SERVER_N_PREDICT = 128

BENCH_CSV_COLUMNS = ["variant", "args", "pp_tok_s", "tg_tok_s", "error"]
SERVER_CSV_COLUMNS = [
    "variant",
    "args",
    "prompt_per_second",
    "predicted_per_second",
    "error",
]

SERVER_COMPLETION_PROMPT = (
    "You are a systems engineer optimizing a local LLM inference service on a "
    "single Linux host with limited GPU VRAM and moderate system RAM. The service "
    "handles interactive requests that require predictable latency while sharing "
    "CPU threads and memory bandwidth with background indexing jobs.\n\n"
    "Explain in clear, numbered engineering steps how to balance GPU layer "
    "offloading, MoE expert placement on CPU, flash attention, and KV-cache "
    "quantization to maximize token throughput without triggering swap or "
    "out-of-memory failures. Include concrete metrics to monitor and key "
    "trade-offs to consider.\n\n"
    "Answer:\n"
)


@dataclasses.dataclass(frozen=True)
class BenchVariant:
    name: str
    extra_args: Tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class ServerVariant:
    name: str
    extra_args: Tuple[str, ...]


def build_bench_variants() -> List[BenchVariant]:
    """Build the llama-bench variant matrix covering MoE CPU offload, baselines, threads, FA, and KV cache."""
    variants: List[BenchVariant] = [
        # Reference points: CPU-only (-ngl 0), partial offload (-ngl 20), and default -ngl.
        BenchVariant(
            name="ref_ngl0_t3_fa0_f16",
            extra_args=("-ngl", "0", "-t", "3", "-fa", "0", "-ctk", "f16", "-ctv", "f16"),
        ),
        BenchVariant(
            name="ref_ngl0_t4_fa0_f16",
            extra_args=("-ngl", "0", "-t", "4", "-fa", "0", "-ctk", "f16", "-ctv", "f16"),
        ),
        BenchVariant(
            name="ref_ngl20_t3_fa0_f16",
            extra_args=("-ngl", "20", "-t", "3", "-fa", "0", "-ctk", "f16", "-ctv", "f16"),
        ),
        BenchVariant(
            name="ref_ngl20_t4_fa0_f16",
            extra_args=("-ngl", "20", "-t", "4", "-fa", "0", "-ctk", "f16", "-ctv", "f16"),
        ),
        BenchVariant(
            name="ref_ngl20_t4_fa1_f16",
            extra_args=("-ngl", "20", "-t", "4", "-fa", "1", "-ctk", "f16", "-ctv", "f16"),
        ),
        BenchVariant(
            name="ref_ngl20_t4_fa1_q8",
            extra_args=("-ngl", "20", "-t", "4", "-fa", "1", "-ctk", "q8_0", "-ctv", "q8_0"),
        ),
        BenchVariant(
            name="ref_ngl_auto_t4_fa0_f16",
            extra_args=("-t", "4", "-fa", "0", "-ctk", "f16", "-ctv", "f16"),
        ),
    ]

    # MoE variants: -ngl 99 + experts on CPU via two equivalent flags:
    # A) --n-cpu-moe 99
    # B) -ot ".ffn_.*_exps.=CPU"
    # KV cache q8_0 requires -fa 1.
    moe_strategies: List[Tuple[str, Tuple[str, ...]]] = [
        ("moe_ncpu", ("-ngl", "99", "--n-cpu-moe", "99")),
        ("moe_ot", ("-ngl", "99", "-ot", ".ffn_.*_exps.=CPU")),
    ]
    fa_kv_configs: List[Tuple[str, Tuple[str, ...]]] = [
        ("fa0_f16", ("-fa", "0", "-ctk", "f16", "-ctv", "f16")),
        ("fa1_f16", ("-fa", "1", "-ctk", "f16", "-ctv", "f16")),
        ("fa1_q8", ("-fa", "1", "-ctk", "q8_0", "-ctv", "q8_0")),
    ]

    for strat_label, strat_args in moe_strategies:
        for threads in (3, 4):
            for kv_label, kv_args in fa_kv_configs:
                variants.append(
                    BenchVariant(
                        name=f"{strat_label}_t{threads}_{kv_label}",
                        extra_args=(*strat_args, "-t", str(threads), *kv_args),
                    )
                )

    return variants


def build_server_variants() -> List[ServerVariant]:
    """Build llama-server variants: baseline without speculation vs ngram-mod speculation."""
    return [
        ServerVariant(name="server_base", extra_args=()),
        ServerVariant(name="server_spec_ngram_mod", extra_args=("--spec-type", "ngram-mod")),
    ]


def resolve_gguf_paths(gguf_path: str) -> Tuple[str, str]:
    """Return (host_dir, container_model_path) for mounting -v host_dir:/models:ro."""
    abs_path = os.path.abspath(gguf_path)
    host_dir = os.path.dirname(abs_path)
    filename = os.path.basename(abs_path)
    return host_dir, f"/models/{filename}"


def build_bench_docker_cmd(
    *,
    image: str,
    host_dir: str,
    container_model: str,
    variant: BenchVariant,
    container_name: Optional[str] = None,
) -> Tuple[List[str], List[str]]:
    """Build full docker run command and the llama-bench argument list."""
    bench_args = [
        "-m",
        container_model,
        *variant.extra_args,
        "-p",
        str(BENCH_PROMPT_TOKENS),
        "-n",
        str(BENCH_GEN_TOKENS),
        "-r",
        str(BENCH_REPS),
        "-o",
        "csv",
    ]
    cmd = ["docker", "run", "--rm", "--gpus", "all"]
    if container_name:
        cmd.extend(["--name", container_name])
    cmd.extend(
        [
            "-v",
            f"{host_dir}:/models:ro",
            image,
            "/app/llama-bench",
            *bench_args,
        ]
    )
    return cmd, bench_args


def build_server_docker_cmd(
    *,
    image: str,
    host_dir: str,
    container_model: str,
    ctx: int,
    variant: ServerVariant,
    container_name: str,
) -> Tuple[List[str], List[str]]:
    """Build full docker run command and the llama-server argument list."""
    server_args = [
        "-m",
        container_model,
        "-ngl",
        "99",
        "--n-cpu-moe",
        "99",
        "-c",
        str(ctx),
        "--host",
        "0.0.0.0",
        "--port",
        str(SERVER_PORT),
        *variant.extra_args,
    ]
    cmd = [
        "docker",
        "run",
        "--rm",
        "--gpus",
        "all",
        "--name",
        container_name,
        "-p",
        f"127.0.0.1:{SERVER_PORT}:{SERVER_PORT}",
        "-v",
        f"{host_dir}:/models:ro",
        image,
        "/app/llama-server",
        *server_args,
    ]
    return cmd, server_args


def format_cmd(cmd: Sequence[str]) -> str:
    """Format an argument sequence into a shell-friendly command string."""
    return shlex.join(cmd)


def parse_free_m_available_mib(text: str) -> Optional[float]:
    """Parse available RAM in MiB from `free -m` output."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) < 2:
        return None

    header_tokens = [tok.lower() for tok in lines[0].split()]
    avail_idx: Optional[int] = None
    if "available" in header_tokens:
        avail_idx = header_tokens.index("available") + 1

    mem_tokens: Optional[List[str]] = None
    for line in lines[1:]:
        tokens = line.split()
        if tokens and tokens[0].lower().startswith("mem"):
            mem_tokens = tokens
            break
    if mem_tokens is None:
        mem_tokens = lines[1].split()

    target = avail_idx if avail_idx is not None else 6
    if 0 <= target < len(mem_tokens):
        try:
            return float(mem_tokens[target])
        except ValueError:
            return None
    return None


def get_available_ram_mib() -> Optional[float]:
    """Run `free -m` and return available RAM in MiB, or None if unavailable."""
    env = dict(os.environ)
    env["LC_ALL"] = "C"
    try:
        proc = subprocess.run(
            ["free", "-m"],
            capture_output=True,
            text=True,
            timeout=5.0,
            env=env,
            check=False,
        )
    except (FileNotFoundError, OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    return parse_free_m_available_mib(proc.stdout)


def parse_llama_bench_csv(stdout: str) -> Tuple[Optional[float], Optional[float]]:
    """Extract (pp_tok_s, tg_tok_s) from `llama-bench -o csv` stdout."""
    lines = stdout.splitlines()
    header_idx: Optional[int] = None
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue
        fields = [f.strip().strip('"') for f in stripped.split(",")]
        if "avg_ts" in fields and "n_prompt" in fields and "n_gen" in fields:
            header_idx = idx
            break

    if header_idx is None:
        return None, None

    csv_text = "\n".join(lines[header_idx:])
    reader = csv.DictReader(io.StringIO(csv_text))
    pp_tok_s: Optional[float] = None
    tg_tok_s: Optional[float] = None

    for row in reader:
        if not row:
            continue
        raw_np = row.get("n_prompt")
        raw_ng = row.get("n_gen")
        raw_ts = row.get("avg_ts")
        if raw_np is None or raw_ng is None or raw_ts is None:
            continue
        try:
            n_prompt = int(raw_np.strip())
            n_gen = int(raw_ng.strip())
            avg_ts = float(raw_ts.strip())
        except ValueError:
            continue
        if n_prompt > 0 and n_gen == 0:
            pp_tok_s = avg_ts
        elif n_gen > 0 and n_prompt == 0:
            tg_tok_s = avg_ts

    return pp_tok_s, tg_tok_s


def summarize_error(text: str, max_len: int = 300) -> str:
    """Extract a concise single-line error message from command stderr/stdout."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return ""

    error_keywords = (
        "error",
        "invalid",
        "unknown",
        "unrecognized",
        "failed",
        "out of memory",
        "oom",
        "cuda",
        "not found",
        "cannot",
    )
    matched = [
        line for line in lines if any(kw in line.lower() for kw in error_keywords)
    ]
    chosen = matched[-2:] if matched else lines[-2:]
    joined = " | ".join(chosen)
    joined = " ".join(joined.split())
    if len(joined) > max_len:
        return joined[: max_len - 3] + "..."
    return joined


def format_float(value: Optional[float]) -> str:
    if value is None:
        return ""
    return f"{value:.2f}"


def append_csv_row(
    csv_path: pathlib.Path,
    columns: Sequence[str],
    row: Dict[str, Any],
) -> None:
    """Append a single row to a CSV file, writing the header if the file is new/empty."""
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    with csv_path.open("a", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(columns))
        if write_header:
            writer.writeheader()
        writer.writerow({col: row.get(col, "") for col in columns})
        fh.flush()


def docker_rm_force(container_name: str) -> None:
    """Force-remove a Docker container if it exists, ignoring errors."""
    try:
        subprocess.run(
            ["docker", "rm", "-f", container_name],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=DOCKER_RM_TIMEOUT_S,
            check=False,
        )
    except (FileNotFoundError, OSError, subprocess.TimeoutExpired):
        pass


def check_server_health(port: int) -> Tuple[bool, Optional[str]]:
    """Query GET /health on 127.0.0.1:<port>. Return (is_ready, status_note)."""
    url = f"http://127.0.0.1:{port}/health"
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            status = getattr(resp, "status", 200)
            body = resp.read().decode("utf-8", errors="replace")
            if status == 200:
                return True, body.strip()
            return False, f"http_{status}"
    except urllib.error.HTTPError as exc:
        # 503 is expected while llama-server is still loading the model.
        return False, f"http_{exc.code}"
    except (urllib.error.URLError, OSError, TimeoutError) as exc:
        return False, str(exc)


def request_server_completion(port: int) -> Dict[str, Any]:
    """Send POST /completion with a fixed prompt and return parsed JSON response."""
    url = f"http://127.0.0.1:{port}/completion"
    payload = {
        "prompt": SERVER_COMPLETION_PROMPT,
        "n_predict": SERVER_N_PREDICT,
        "cache_prompt": False,
        "temperature": 0.0,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=SERVER_REQUEST_TIMEOUT_S) as resp:
        raw_body = resp.read().decode("utf-8", errors="replace")
    return json.loads(raw_body)


def run_bench_mode(
    *,
    image: str,
    host_dir: str,
    container_model: str,
    out_dir: pathlib.Path,
    variants: Sequence[BenchVariant],
) -> None:
    """Execute all llama-bench variants, saving CSV results and raw stdout files."""
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "llamacpp_bench.csv"
    pid = os.getpid()

    for idx, variant in enumerate(variants, start=1):
        container_name = f"llamacpp-bench-{pid}-{idx}"
        cmd, bench_args = build_bench_docker_cmd(
            image=image,
            host_dir=host_dir,
            container_model=container_model,
            variant=variant,
            container_name=container_name,
        )
        args_str = format_cmd(bench_args)
        print(f"[bench {idx}/{len(variants)}] {variant.name}", flush=True)

        avail_mib = get_available_ram_mib()
        if avail_mib is not None and avail_mib < LOW_RAM_THRESHOLD_MIB:
            print(
                f"  -> pominieto: low_ram (available={avail_mib:.0f} MiB < {LOW_RAM_THRESHOLD_MIB} MiB)",
                flush=True,
            )
            append_csv_row(
                csv_path,
                BENCH_CSV_COLUMNS,
                {
                    "variant": variant.name,
                    "args": args_str,
                    "pp_tok_s": "",
                    "tg_tok_s": "",
                    "error": "low_ram",
                },
            )
            continue

        pp_tok_s: Optional[float] = None
        tg_tok_s: Optional[float] = None
        error_msg = ""
        stdout_text = ""
        stderr_text = ""

        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=BENCH_TIMEOUT_S,
                check=False,
            )
            stdout_text = proc.stdout or ""
            stderr_text = proc.stderr or ""
            if proc.returncode != 0:
                detail = summarize_error(stderr_text) or summarize_error(stdout_text)
                error_msg = f"exit_code={proc.returncode}"
                if detail:
                    error_msg = f"{error_msg}: {detail}"
            else:
                pp_tok_s, tg_tok_s = parse_llama_bench_csv(stdout_text)
                if pp_tok_s is None and tg_tok_s is None:
                    detail = summarize_error(stderr_text) or summarize_error(stdout_text)
                    error_msg = "parse_error: missing avg_ts in llama-bench CSV output"
                    if detail:
                        error_msg = f"{error_msg} ({detail})"
        except subprocess.TimeoutExpired as exc:
            if isinstance(exc.stdout, bytes):
                stdout_text = exc.stdout.decode("utf-8", errors="replace")
            elif isinstance(exc.stdout, str):
                stdout_text = exc.stdout
            if isinstance(exc.stderr, bytes):
                stderr_text = exc.stderr.decode("utf-8", errors="replace")
            elif isinstance(exc.stderr, str):
                stderr_text = exc.stderr
            error_msg = f"timeout_{BENCH_TIMEOUT_S}s"
            docker_rm_force(container_name)
        except OSError as exc:
            error_msg = f"os_error: {exc}"
        except BaseException:
            docker_rm_force(container_name)
            raise

        (raw_dir / f"{variant.name}.stdout.txt").write_text(stdout_text, encoding="utf-8")
        if stderr_text:
            (raw_dir / f"{variant.name}.stderr.txt").write_text(stderr_text, encoding="utf-8")

        if error_msg:
            print(f"  -> blad: {error_msg}", flush=True)
        else:
            print(
                f"  -> pp={format_float(pp_tok_s)} tok/s, tg={format_float(tg_tok_s)} tok/s",
                flush=True,
            )

        append_csv_row(
            csv_path,
            BENCH_CSV_COLUMNS,
            {
                "variant": variant.name,
                "args": args_str,
                "pp_tok_s": format_float(pp_tok_s),
                "tg_tok_s": format_float(tg_tok_s),
                "error": error_msg,
            },
        )


def run_server_mode(
    *,
    image: str,
    host_dir: str,
    container_model: str,
    ctx: int,
    out_dir: pathlib.Path,
    variants: Sequence[ServerVariant],
) -> None:
    """Run llama-server variants in Docker, query /health and /completion, and always clean up."""
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "llamacpp_server.csv"
    pid = os.getpid()

    for idx, variant in enumerate(variants, start=1):
        container_name = f"llamacpp-server-{pid}-{idx}"
        cmd, server_args = build_server_docker_cmd(
            image=image,
            host_dir=host_dir,
            container_model=container_model,
            ctx=ctx,
            variant=variant,
            container_name=container_name,
        )
        args_str = format_cmd(server_args)
        print(f"[server {idx}/{len(variants)}] {variant.name}", flush=True)

        avail_mib = get_available_ram_mib()
        if avail_mib is not None and avail_mib < LOW_RAM_THRESHOLD_MIB:
            print(
                f"  -> pominieto: low_ram (available={avail_mib:.0f} MiB < {LOW_RAM_THRESHOLD_MIB} MiB)",
                flush=True,
            )
            append_csv_row(
                csv_path,
                SERVER_CSV_COLUMNS,
                {
                    "variant": variant.name,
                    "args": args_str,
                    "prompt_per_second": "",
                    "predicted_per_second": "",
                    "error": "low_ram",
                },
            )
            continue

        log_path = raw_dir / f"{variant.name}.log.txt"
        resp_path = raw_dir / f"{variant.name}.response.json"
        prompt_tps: Optional[float] = None
        predicted_tps: Optional[float] = None
        error_msg = ""

        # Clean up any accidental stale container with the same name first.
        docker_rm_force(container_name)

        proc: Optional[subprocess.Popen[str]] = None
        try:
            with log_path.open("w", encoding="utf-8") as log_fh:
                proc = subprocess.Popen(
                    cmd,
                    stdout=log_fh,
                    stderr=subprocess.STDOUT,
                    text=True,
                )

                # Wait for /health to become ready or for container process to exit early.
                deadline = time.monotonic() + SERVER_START_TIMEOUT_S
                ready = False
                last_note = ""
                while time.monotonic() < deadline:
                    rc = proc.poll()
                    if rc is not None:
                        log_fh.flush()
                        log_text = log_path.read_text(encoding="utf-8", errors="replace")
                        detail = summarize_error(log_text)
                        error_msg = f"server_exited(rc={rc})"
                        if detail:
                            error_msg = f"{error_msg}: {detail}"
                        break
                    is_ready, note = check_server_health(SERVER_PORT)
                    if is_ready:
                        ready = True
                        break
                    if note:
                        last_note = note
                    time.sleep(SERVER_POLL_INTERVAL_S)

                if not ready and not error_msg:
                    error_msg = f"health_timeout_{SERVER_START_TIMEOUT_S}s"
                    if last_note:
                        error_msg = f"{error_msg} ({last_note})"

                if ready:
                    try:
                        data = request_server_completion(SERVER_PORT)
                        resp_path.write_text(
                            json.dumps(data, indent=2, ensure_ascii=False),
                            encoding="utf-8",
                        )
                        if "error" in data and data["error"]:
                            error_msg = f"api_error: {data['error']}"
                        else:
                            timings = data.get("timings")
                            if isinstance(timings, dict):
                                raw_pp = timings.get("prompt_per_second")
                                raw_tg = timings.get("predicted_per_second")
                                if isinstance(raw_pp, (int, float)):
                                    prompt_tps = float(raw_pp)
                                if isinstance(raw_tg, (int, float)):
                                    predicted_tps = float(raw_tg)
                            if prompt_tps is None and predicted_tps is None:
                                error_msg = "parse_error: missing timings in /completion response"
                    except urllib.error.HTTPError as exc:
                        body = exc.read().decode("utf-8", errors="replace")
                        detail = summarize_error(body)
                        error_msg = f"http_error_{exc.code}"
                        if detail:
                            error_msg = f"{error_msg}: {detail}"
                    except (urllib.error.URLError, OSError, TimeoutError, ValueError) as exc:
                        error_msg = f"request_error: {exc}"
        except OSError as exc:
            error_msg = f"os_error: {exc}"
        finally:
            docker_rm_force(container_name)
            if proc is not None:
                try:
                    proc.wait(timeout=10.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    try:
                        proc.wait(timeout=5.0)
                    except subprocess.TimeoutExpired:
                        pass

        if error_msg:
            print(f"  -> blad: {error_msg}", flush=True)
        else:
            print(
                f"  -> prompt={format_float(prompt_tps)} tok/s, predicted={format_float(predicted_tps)} tok/s",
                flush=True,
            )

        append_csv_row(
            csv_path,
            SERVER_CSV_COLUMNS,
            {
                "variant": variant.name,
                "args": args_str,
                "prompt_per_second": format_float(prompt_tps),
                "predicted_per_second": format_float(predicted_tps),
                "error": error_msg,
            },
        )


def print_dry_run(
    *,
    mode: str,
    image: str,
    host_dir: str,
    container_model: str,
    ctx: int,
    bench_variants: Sequence[BenchVariant],
    server_variants: Sequence[ServerVariant],
) -> None:
    """Print all docker run commands without invoking Docker or host tools."""
    if mode in ("bench", "all"):
        print("# === MODE: bench ===")
        for variant in bench_variants:
            cmd, _ = build_bench_docker_cmd(
                image=image,
                host_dir=host_dir,
                container_model=container_model,
                variant=variant,
            )
            print(f"# [bench] {variant.name}")
            print(format_cmd(cmd))

    if mode in ("server", "all"):
        if mode == "all":
            print()
        print("# === MODE: server ===")
        for variant in server_variants:
            container_name = f"llamacpp-{variant.name}"
            cmd, _ = build_server_docker_cmd(
                image=image,
                host_dir=host_dir,
                container_model=container_model,
                ctx=ctx,
                variant=variant,
                container_name=container_name,
            )
            print(f"# [server] {variant.name}")
            print(format_cmd(cmd))


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Uruchamia benchmarki llama-bench i llama-server w kontenerze Docker."
    )
    parser.add_argument(
        "--gguf",
        required=True,
        help="Sciezka do pliku modelu .gguf na hoscie (katalog montowany jako /models:ro).",
    )
    parser.add_argument(
        "--image",
        default=DEFAULT_IMAGE,
        help=f"Nazwa obrazu Dockera (domyslnie: {DEFAULT_IMAGE}).",
    )
    parser.add_argument(
        "--out",
        default=DEFAULT_OUT,
        help=f"Katalog wynikowy dla plikow CSV i raw/ (domyslnie: {DEFAULT_OUT}).",
    )
    parser.add_argument(
        "--ctx",
        type=int,
        default=DEFAULT_CTX,
        help=f"Rozmiar kontekstu dla llama-server (domyslnie: {DEFAULT_CTX}).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Nie uruchamia Dockera ani free -m; wypisuje liste polecen docker run i konczy z kodem 0.",
    )
    parser.add_argument(
        "--mode",
        choices=["bench", "server", "all"],
        default=DEFAULT_MODE,
        help=f"Tryb pracy: bench, server lub all (domyslnie: {DEFAULT_MODE}).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    if args.ctx <= 0:
        print("Blad: --ctx musi byc liczba dodatnia.", file=sys.stderr)
        return 2

    if not args.gguf.strip():
        print("Blad: --gguf nie moze byc pusty.", file=sys.stderr)
        return 2

    host_dir, container_model = resolve_gguf_paths(args.gguf)
    bench_variants = build_bench_variants()
    server_variants = build_server_variants()

    if args.dry_run:
        print_dry_run(
            mode=args.mode,
            image=args.image,
            host_dir=host_dir,
            container_model=container_model,
            ctx=args.ctx,
            bench_variants=bench_variants,
            server_variants=server_variants,
        )
        return 0

    if not os.path.isfile(args.gguf):
        print(f"Blad: plik modelu nie istnieje: {args.gguf}", file=sys.stderr)
        return 2

    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Convert SIGTERM into KeyboardInterrupt so finally blocks always run `docker rm -f`.
    prev_sigterm = signal.getsignal(signal.SIGTERM)

    def _handle_sigterm(_signum: int, _frame: Any) -> None:
        raise KeyboardInterrupt("SIGTERM received")

    signal.signal(signal.SIGTERM, _handle_sigterm)
    try:
        if args.mode in ("bench", "all"):
            run_bench_mode(
                image=args.image,
                host_dir=host_dir,
                container_model=container_model,
                out_dir=out_dir,
                variants=bench_variants,
            )
        if args.mode in ("server", "all"):
            run_server_mode(
                image=args.image,
                host_dir=host_dir,
                container_model=container_model,
                ctx=args.ctx,
                out_dir=out_dir,
                variants=server_variants,
            )
    except KeyboardInterrupt:
        print("\nPrzerwano przez uzytkownika; kontenery zostaly posprzatane.", file=sys.stderr)
        return 130
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)

    return 0


if __name__ == "__main__":
    sys.exit(main())
