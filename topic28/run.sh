#!/usr/bin/env bash
# Temat 28 "Small New Models That Actually Fit a 4 GB GPU": testy na GTX 960.
# Użycie: ./run.sh check | pull | info | speed | tools | needle | page | all | llamacpp
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

NEW="hf.co/Nanbeige/Nanbeige4.3-3B-GGUF:Q4_K_M gemma4:e2b-it-qat"   # ok. 2,8 + 4,3 GB do pobrania
[ "${Q6:-0}" = 1 ] && NEW="$NEW hf.co/Nanbeige/Nanbeige4.3-3B-GGUF:Q6_K"   # +3,7 GB
[ "${E4B:-0}" = 1 ] && NEW="$NEW gemma4:e4b-it-qat"                        # +6,1 GB, nie zmieści się w 4 GB
OLD="qwen3.5:4b qwen3:4b gemma3:4b"                       # już na dysku, 0 GB
# MoE juz na dysku; nie miesci sie w 4 GB (czesc liczy CPU), dlatego tylko test narzedzi
MOE="hf.co/unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF:UD-IQ2_M"
HOST="http://127.0.0.1:11434"
CONTAINER="ai_ollama"
LOCK="/run/jarvis-locks/bench-topic28.lock"

die() { echo "BŁĄD: $*" >&2; exit 1; }

# Lock z heartbeatem: idle-shutdown nie wyłączy serwera w trakcie pomiaru.
lock() {
  ls /run/jarvis-locks/ytf-*.lock >/dev/null 2>&1 && die "pipeline coś liczy (lock ytf-*), spróbuj później"
  touch "$LOCK"
  ( while sleep 60; do touch "$LOCK"; done ) &
  BEAT=$!
  trap 'kill $BEAT 2>/dev/null || true; rm -f "$LOCK"' EXIT
}

has_model() { docker exec "$CONTAINER" ollama show "$1" >/dev/null 2>&1; }

check() {
  nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
  free -h | sed -n 1,2p
  df -h /mnt/data | tail -1
  curl -fsS -m 5 "$HOST/api/version"; echo
  for m in $OLD $NEW; do if has_model "$m"; then echo "jest:  $m"; else echo "brak:  $m"; fi; done
}

pull() {
  for m in $NEW; do
    has_model "$m" || docker exec "$CONTAINER" ollama pull "$m" || echo "UWAGA: nie udało się pobrać $m"
  done
  docker exec "$CONTAINER" ollama list
}

# Sprzęt, wersje i dane modeli (ładuje każdy model na chwilę, żeby odczytać warstwy na GPU).
info() {
  local models=()
  for m in $OLD $NEW; do if has_model "$m"; then models+=("$m"); fi; done
  [ ${#models[@]} -gt 0 ] || die "brak modeli, najpierw ./run.sh pull"
  python3 report.py info "${models[@]}"
}

speed() {
  local models=""
  for m in $OLD $NEW; do has_model "$m" && models="$models${models:+,}$m"; done
  [ -n "$models" ] || die "brak modeli, najpierw ./run.sh pull"
  python3 ../bench.py --host "$HOST" --models "$models" --ctx 4096,8192 --gpu-layers auto,0 \
    --container "$CONTAINER" --out out/speed
}

tools() {
  for m in $OLD $NEW $MOE; do
    has_model "$m" || continue
    python3 tool_test.py --backend ollama --model "$m" --host "$HOST" || true
    docker exec "$CONTAINER" ollama stop "$m" >/dev/null 2>&1 || true
  done
}

# Needle w osobnym kontenerze: nic nie instalujemy w systemie. Pobiera obraz Pythona i wagi (~30 MB).
needle() {
  mkdir -p .needle
  docker run --rm -u "$(id -u):$(id -g)" -v "$PWD":/w -w /w \
    -e HOME=/w/.needle -e XDG_CACHE_HOME=/w/.needle/cache -e CACTUS_TELEMETRY=0 -e DO_NOT_TRACK=1 \
    python:3.13-slim sh -c 'python -m venv .needle/venv && .needle/venv/bin/pip install -q cactus-compute \
      && .needle/venv/bin/python tool_test.py --backend needle'
}

# TYLKO gdy Ollama nie umie załadować Nanbeige. UWAGA: obrazy CUDA to kilka GB z limitu 5G,
# kompilacja trwa długo. Używa GGUF już pobranego przez Ollamę.
llamacpp() {
  local m="hf.co/Nanbeige/Nanbeige4.3-3B-GGUF:Q4_K_M" blob vol host_blob
  has_model "$m" || die "najpierw ./run.sh pull"
  blob=$(docker exec "$CONTAINER" ollama show --modelfile "$m" | awk '/^FROM \//{print $2; exit}')
  vol=$(docker inspect -f '{{range .Mounts}}{{if eq .Destination "/root/.ollama"}}{{.Source}}{{end}}{{end}}' "$CONTAINER")
  host_blob="${blob/#\/root\/.ollama/$vol}"
  [ -n "$vol" ] && [ -n "$blob" ] || die "nie znalazłem pliku GGUF w kontenerze $CONTAINER"
  docker image inspect llamacpp-bench >/dev/null 2>&1 || docker build -t llamacpp-bench ../llamacpp
  docker rm -f llamacpp-t28 >/dev/null 2>&1 || true
  docker run -d --name llamacpp-t28 --gpus all -p 127.0.0.1:8089:8089 -v "$host_blob":/m.gguf:ro \
    llamacpp-bench llama-server -m /m.gguf --jinja -ngl 99 -c 4096 --host 0.0.0.0 --port 8089
  for _ in $(seq 1 60); do curl -fsS -m 3 http://127.0.0.1:8089/health >/dev/null 2>&1 && break; sleep 5; done
  python3 tool_test.py --backend openai --model nanbeige4.3-q4-llamacpp --host http://127.0.0.1:8089 || true
  docker logs llamacpp-t28 > out/llamacpp-server.log 2>&1 || true
  docker rm -f llamacpp-t28 >/dev/null
  echo "Po testach: docker rmi llamacpp-bench"
}

mkdir -p out
case "${1:-}" in
  check)    check ;;
  pull)     lock; pull ;;
  info)     lock; info ;;
  speed)    lock; speed ;;
  page)     python3 report.py page ;;
  tools)    lock; tools ;;
  needle)   lock; needle ;;
  llamacpp) lock; llamacpp ;;
  all)      lock; check; pull; info; speed; tools; needle || echo "UWAGA: Needle nie ruszył"; python3 report.py page ;;
  *)        die "użycie: ./run.sh check | pull | info | speed | tools | needle | page | all | llamacpp" ;;
esac
