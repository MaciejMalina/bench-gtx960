#!/usr/bin/env python3
"""Temat 28: dane do publicznej strony z wynikami (jak benchmarks/gtx960.html).

  report.py info   sprzęt, wersje i dane modeli (rozmiar, warstwy na GPU) -> out/info.json
  report.py page   info.json + wyniki -> out/small-models-4gb.html (szkic strony)

Strona jest publiczna i anonimowa: nie zbieramy nazw hostów, adresów ani innych usług.
"""
from __future__ import annotations

import csv
import datetime as dt
import html
import json
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

HOST = "http://127.0.0.1:11434"
CONTAINER = "ai_ollama"
OUT = Path("out")
OLLAMA_ENV = ("OLLAMA_FLASH_ATTENTION", "OLLAMA_KV_CACHE_TYPE", "OLLAMA_NUM_PARALLEL", "OLLAMA_CONTEXT_LENGTH")
NEEDLE = "needle3"


def sh(*cmd: str) -> str:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=600, errors="replace")
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return (p.stdout + (p.stderr if cmd[:2] == ("docker", "logs") else "")).strip() if p.returncode == 0 else ""


def api(path: str, body: dict | None = None) -> dict:
    req = urllib.request.Request(HOST + path, json.dumps(body).encode() if body else None,
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            return json.load(r)
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)[:200]}


def offloaded(logs: str) -> str:
    """Ostatnie 'offloaded N/M layers to GPU' z logów Ollamy -> 'N of M'."""
    found = re.findall(r"offload(?:ed|ing) (\d+)/(\d+) layers", logs)
    return f"{found[-1][0]} of {found[-1][1]}" if found else ""


def machine() -> dict:
    cpu = Path("/proc/cpuinfo").read_text(errors="replace")
    mem = dict(re.findall(r"(\w+):\s+(\d+) kB", Path("/proc/meminfo").read_text()))
    osr = dict(re.findall(r'(\w+)="?([^"\n]*)"?', Path("/etc/os-release").read_text()))
    gpu = sh("nvidia-smi", "--query-gpu=name,memory.total,driver_version,compute_cap", "--format=csv,noheader")
    env = sh("docker", "inspect", "-f", "{{range .Config.Env}}{{println .}}{{end}}", CONTAINER)
    return {
        "date": dt.date.today().isoformat(),
        "cpu": (re.findall(r"model name\s*:\s*(.+)", cpu) or ["?"])[0].strip(),
        "cores": len(re.findall(r"^processor", cpu, re.M)),
        "avx2": " avx2 " in cpu,
        "ram_total_gb": round(int(mem.get("MemTotal", 0)) / 1024**2, 1),
        "ram_free_gb": round(int(mem.get("MemAvailable", 0)) / 1024**2, 1),
        "gpu": [x.strip() for x in gpu.split(",")] if gpu else [],
        "os": osr.get("PRETTY_NAME", ""),
        "ollama": api("/api/version").get("version", ""),
        "ollama_env": [line for line in env.splitlines() if line.split("=")[0] in OLLAMA_ENV],
        "llamacpp_commit": sh("docker", "run", "--rm", "llamacpp-bench", "cat", "/out/LLAMA_COMMIT")
        if sh("docker", "image", "inspect", "-f", "ok", "llamacpp-bench") else "",
    }


def model_info(name: str) -> dict:
    show = api("/api/show", {"model": name})
    det = show.get("details") or {}
    tags = {m.get("name"): m.get("size", 0) for m in api("/api/tags").get("models", [])}
    lic = next((line.strip() for line in str(show.get("license", "")).splitlines() if line.strip()), "")
    out = {"model": name, "file_gb": round(tags.get(name, 0) / 1e9, 2), "params": det.get("parameter_size", ""),
           "quant": det.get("quantization_level", ""), "license": lic[:80],
           "capabilities": show.get("capabilities", []), "load": {}}
    for ctx in (4096, 8192):
        since = dt.datetime.now(dt.timezone.utc).isoformat()
        r = api("/api/generate", {"model": name, "options": {"num_ctx": ctx}, "keep_alive": "2m"})
        running = next((m for m in api("/api/ps").get("models", []) if m.get("name") == name), {})
        size = running.get("size", 0)
        out["load"][str(ctx)] = {
            "layers": offloaded(sh("docker", "logs", "--since", since, CONTAINER)),
            "gpu_percent": round(100 * running.get("size_vram", 0) / size) if size else None,
            "loaded_gb": round(size / 1e9, 2), "error": r.get("error", ""),
        }
        api("/api/generate", {"model": name, "keep_alive": 0})
    return out


def collect(models: list[str]) -> None:
    info = {"machine": machine(), "models": [model_info(m) for m in models]}
    OUT.mkdir(exist_ok=True)
    (OUT / "info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(json.dumps(info, indent=1))


def latest(path: Path, key) -> dict:
    """Ostatni wiersz na klucz (ponowne uruchomienia dopisują do CSV)."""
    if not path.exists():
        return {}
    with path.open(encoding="utf-8", newline="") as f:
        return {key(r): r for r in csv.DictReader(f)}


def pair(rows: dict, model: str, gpu: str, col: str, digits: int) -> str:
    vals = []
    for ctx in ("4096", "8192"):
        r = rows.get((model, ctx, gpu))
        try:
            vals.append(f"{float(r[col]):.{digits}f}" if r and not r.get("error") else "failed" if r else "–")
        except (ValueError, KeyError):
            vals.append("–")
    return " / ".join(vals)


def short(name: str) -> str:
    return name.split("/")[-1].replace("-GGUF", "")


def table(head: list[str], rows: list[list[str]]) -> str:
    th = "".join(f"<th>{html.escape(h)}</th>" for h in head)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in r) + "</tr>\n" for r in rows)
    return f"<table>\n<tr>{th}</tr>\n{body}</table>"


def render(info: dict, speed: dict, tools: dict) -> str:
    m = info["machine"]
    gpu = m.get("gpu") or ["?", "?", "?", "?"]
    models = info["models"]
    speed_rows, meta = [], []
    for x in models:
        name = x["model"]
        layers = " / ".join(str(x["load"].get(c, {}).get("layers") or "?") for c in ("4096", "8192"))
        for mode, label in (("auto", f"auto ({layers})"), ("0", "0 (CPU only)")):
            speed_rows.append([short(name), f"{x['file_gb']} GB" if mode == "auto" else "", label,
                               pair(speed, name, mode, "gen_tok_s", 1), pair(speed, name, mode, "prompt_tok_s", 0),
                               pair(speed, name, mode, "vram_mib_peak", 0) if mode == "auto" else ""])
        meta.append([short(name), x.get("params", ""), x.get("quant", ""), x.get("license", ""),
                     ", ".join(x.get("capabilities", []))])
    tool_rows = [[short(k), f"{r['passed']} / {r['total']}" if not r.get("error") or r["passed"] != "0" else "did not run",
                  r.get("median_s", "")] for k, r in tools.items()]
    software = [f"{m['cpu']} ({m['cores']} threads{', AVX2' if m['avx2'] else ''}), {m['ram_total_gb']} GB RAM, "
                f"{gpu[0]} {gpu[1]} (compute capability {gpu[-1]}).",
                f"About {m['ram_free_gb']} GB of RAM free during the test (other services kept running).",
                f"NVIDIA driver {gpu[2]}, Ollama {m['ollama']} in Docker, {m['os']}."
                + (f" llama.cpp commit {m['llamacpp_commit'][:8]}." if m.get("llamacpp_commit") else ""),
                "Ollama settings: " + (", ".join(m.get("ollama_env", [])) or "defaults") + ".",
                "Generation speed = eval_count / eval_duration from the Ollama API; prompt speed from prompt_eval. "
                "Temperature 0, one run per setting."]
    title = "Small new models on a GTX 960 (4 GB)"
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Homelab Hours: {title}</title>
<link rel="stylesheet" href="../style.css">
</head>
<body>
<main>
<a class="brand" href="../index.html">Homelab <span>Hours</span></a>
<h1>{title}</h1>
<p>Measured on {m['date']} for a Homelab Hours video. All numbers below are our own single-machine measurements,
not a lab benchmark: treat differences under about 1 token/s as noise.</p>

<h2>Test machine and software</h2>
<ul>
{"".join(f"  <li>{html.escape(s)}</li>{chr(10)}" for s in software)}</ul>

<h2>1. Speed (Ollama, 4k / 8k context)</h2>
<p>“auto” means Ollama decides how many layers fit on the GPU.</p>
{table(["Model", "File", "GPU layers", "Generation tok/s", "Prompt tok/s", "Peak VRAM (MiB)"], speed_rows)}

<h2>2. Tool calls</h2>
<p>Sixteen home-server commands per model: twelve need exactly one tool call, four must not call anything.
Thinking mode off. Needle runs on the CPU only.</p>
{table(["Model", "Correct", "Median time (s)"], tool_rows)}

<h2>3. Models</h2>
{table(["Model", "Parameters", "Quantization", "License", "Capabilities"], meta)}

<h2>4. Quality spot check</h2>
<p><!-- UZUPEŁNIĆ po przeczytaniu out/speed/answers: oceny 1-5, „non-English answer”. --></p>

<h2>What we did not test</h2>
<p><!-- UZUPEŁNIĆ --></p>

<p class="note">Homelab Hours · <a href="../index.html">home</a></p>
</main>
</body>
</html>
"""


def page() -> None:
    info = json.loads((OUT / "info.json").read_text(encoding="utf-8"))
    speed = latest(OUT / "speed" / "results.csv", lambda r: (r["model"], r["num_ctx"], r["num_gpu"]))
    tools = latest(OUT / "tools" / "summary.csv", lambda r: r["model"])
    target = OUT / "small-models-4gb.html"
    target.write_text(render(info, speed, tools), encoding="utf-8")
    print(f"szkic strony: {target.resolve()}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["info"] and sys.argv[2:]:
        collect(sys.argv[2:])
    elif sys.argv[1:] == ["page"]:
        page()
    else:
        raise SystemExit("użycie: report.py info MODEL... | report.py page")
