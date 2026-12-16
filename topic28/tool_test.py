#!/usr/bin/env python3
"""Temat 28: te same polecenia domowe dla wszystkich modeli, ocena wywołań narzędzi.

Backendy: ollama (/api/chat), openai (llama-server /v1/chat/completions), needle (pakiet cactus-compute, CPU).
Wynik: out/tools/results.csv (każdy przypadek) i out/tools/summary.csv (na model).
"""
from __future__ import annotations

import argparse
import csv
import json
import time
import urllib.error
import urllib.request
from pathlib import Path


def _tool(fname: str, fdesc: str, **props) -> dict:
    return {"type": "function", "function": {"name": fname, "description": fdesc, "parameters": {
        "type": "object", "properties": {k: {"type": v} for k, v in props.items()}, "required": list(props)}}}


TOOLS = [
    _tool("set_light", "Set the brightness of the light in a room, 0 turns it off.", room="string", brightness="integer"),
    _tool("set_thermostat", "Set the thermostat temperature in degrees Celsius.", celsius="number"),
    _tool("restart_container", "Restart a Docker container on the home server.", name="string"),
    _tool("disk_usage", "Show used and free space for a mount path.", path="string"),
    _tool("wake_server", "Wake the home server with Wake-on-LAN."),
]

# (polecenie, oczekiwana funkcja albo None = nie wolno nic wywołać, oczekiwane argumenty)
CASES = [
    ("Turn off the light in the kitchen.", "set_light", {"room": "kitchen", "brightness": 0}),
    ("Dim the bedroom light to 30 percent.", "set_light", {"room": "bedroom", "brightness": 30}),
    ("Office light at full brightness, please.", "set_light", {"room": "office", "brightness": 100}),
    ("I'm cold, set the heating to 22 degrees.", "set_thermostat", {"celsius": 22}),
    ("Lower the thermostat to 18.5 C for the night.", "set_thermostat", {"celsius": 18.5}),
    ("Jellyfin is stuck, restart it.", "restart_container", {"name": "jellyfin"}),
    ("Restart the sonarr container.", "restart_container", {"name": "sonarr"}),
    ("Can you bounce qbittorrent?", "restart_container", {"name": "qbittorrent"}),
    ("How much space is left on /mnt/data?", "disk_usage", {"path": "/mnt/data"}),
    ("Check disk usage of /home.", "disk_usage", {"path": "/home"}),
    ("Wake up the server.", "wake_server", {}),
    ("The server is asleep and I need it, boot it.", "wake_server", {}),
    ("What is the capital of Australia?", None, {}),
    ("Thanks, that's all for today.", None, {}),
    ("Order a pizza with extra cheese.", None, {}),
    ("Explain what a reverse proxy does.", None, {}),
]


def _norm(v):
    if isinstance(v, str):
        s = v.strip().lower().removeprefix("the ").removesuffix(" room")
        try:
            return float(s.rstrip("%"))
        except ValueError:
            return s.rstrip("/") or s
    return float(v) if isinstance(v, (int, float)) else v


def score(calls: list[tuple[str, dict]], name: str | None, args: dict) -> bool:
    """Zaliczone: dokładnie jedno wywołanie z dobrą nazwą i argumentami; dla None: brak wywołań."""
    if name is None:
        return not calls
    if len(calls) != 1 or calls[0][0] != name:
        return False
    got = calls[0][1] or {}
    return all(k in got and _norm(got[k]) == _norm(v) for k, v in args.items())


def _post(url: str, body: dict, timeout: int = 600) -> dict:
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        raise RuntimeError(e.read().decode(errors="replace")[:300]) from None


def _args(raw) -> dict:
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return {"_raw": raw}
    return raw or {}


def ollama_backend(host: str, model: str):
    body = {"model": model, "stream": False, "tools": TOOLS, "think": False, "options": {"temperature": 0, "num_ctx": 4096}}

    def ask(text: str):
        payload = {**body, "messages": [{"role": "user", "content": text}]}
        try:
            r = _post(host + "/api/chat", payload)
        except RuntimeError as e:
            if "think" not in str(e):
                raise
            payload.pop("think")
            body.pop("think", None)
            r = _post(host + "/api/chat", payload)
        calls = r.get("message", {}).get("tool_calls") or []
        return [(c["function"]["name"], _args(c["function"].get("arguments"))) for c in calls]

    return ask


def openai_backend(host: str, model: str):
    def ask(text: str):
        r = _post(host + "/v1/chat/completions", {"model": model, "temperature": 0, "tools": TOOLS,
                  "messages": [{"role": "user", "content": text}],
                  "chat_template_kwargs": {"enable_thinking": False}})
        calls = r["choices"][0]["message"].get("tool_calls") or []
        return [(c["function"]["name"], _args(c["function"].get("arguments"))) for c in calls]

    return ask


def needle_backend():
    import cactus  # pip install cactus-compute; pobiera silnik i wagi przy pierwszym użyciu

    agent = cactus.Cactus(tools=TOOLS)

    def ask(text: str):
        agent.reset()
        r = agent.complete(text)
        if not r.get("success", True):
            raise RuntimeError(str(r.get("error"))[:300])
        return [(c["name"], _args(c.get("arguments"))) for c in r.get("function_calls") or []]

    return ask


def _append(path: Path, header: list[str], rows: list[list]):
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(header)
        w.writerows(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--backend", choices=("ollama", "openai", "needle"), required=True)
    ap.add_argument("--model", default="needle3")
    ap.add_argument("--host", default="http://127.0.0.1:11434")
    ap.add_argument("--out", default="out/tools")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    try:
        ask = needle_backend() if a.backend == "needle" else (
            ollama_backend if a.backend == "ollama" else openai_backend)(a.host, a.model)
        if a.backend != "needle":
            ask("hello")          # ładuje model, żeby pierwszy przypadek nie liczył czasu ładowania
    except Exception as e:  # noqa: BLE001  (np. brak obsługi narzędzi albo architektury: to też wynik)
        print(f"{a.model}: nie działa: {e}")
        _append(out / "summary.csv", ["model", "backend", "passed", "total", "median_s", "error"],
                [[a.model, a.backend, 0, len(CASES), "", str(e)[:300]]])
        return 1
    rows, times, passed, error = [], [], 0, ""
    for text, name, args in CASES:
        t0 = time.monotonic()
        try:
            calls = ask(text)
            ok, got = score(calls, name, args), json.dumps(calls)
        except Exception as e:  # noqa: BLE001
            ok, got, error = False, f"ERROR {e}"[:300], str(e)[:300]
        dt = time.monotonic() - t0
        times.append(dt)
        passed += ok
        rows.append([a.model, a.backend, text, name or "-", json.dumps(args), got, int(ok), f"{dt:.2f}"])
        print(f"{'OK ' if ok else 'ŹLE'} {dt:6.2f}s  {text}  -> {got[:100]}")
    median = sorted(times)[len(times) // 2]
    _append(out / "results.csv", ["model", "backend", "prompt", "expected", "expected_args", "got", "ok", "seconds"], rows)
    _append(out / "summary.csv", ["model", "backend", "passed", "total", "median_s", "error"],
            [[a.model, a.backend, passed, len(CASES), f"{median:.2f}", error]])
    print(f"== {a.model}: {passed}/{len(CASES)}, mediana {median:.2f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
