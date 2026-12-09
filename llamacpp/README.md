# Benchmark `llama.cpp` (GTX 960, CUDA 12, SM 5.2)

Katalog `llamacpp/` zawiera multi-stage `Dockerfile` budujący binaria `llama-bench` i `llama-server` z obsługą CUDA dla architektury Maxwell (`CMAKE_CUDA_ARCHITECTURES=52`) oraz skrypt `run_llamacpp.py` korzystający wyłącznie z biblioteki standardowej Pythona 3.9+.

## 1. Budowanie obrazu tymczasowego na serwerze Linux

Obraz jest tymczasowy — budowany bezpośrednio na serwerze z GPU przed uruchomieniem testów i usuwany po zakończeniu benchmarku:

```bash
docker build -t llamacpp-bench llamacpp/
```

Opcjonalnie można przypiąć konkretny tag, gałąź lub hash commita repozytorium `llama.cpp`:

```bash
docker build --build-arg LLAMA_REF=<commit-lub-tag> -t llamacpp-bench llamacpp/
```

Zapisany hash zbudowanego commita `llama.cpp` można sprawdzić poleceniem:

```bash
docker run --rm llamacpp-bench cat /out/LLAMA_COMMIT
```

## 2. Użycie `run_llamacpp.py`

### Podgląd poleceń (`--dry-run`, działa też na Windowsie)

Tryb `--dry-run` nie wywołuje Dockera ani `free -m`, nie wymaga obecności pliku `.gguf` na dysku i wypisuje kompletną listę poleceń `docker run`:

```bash
python llamacpp/run_llamacpp.py --gguf x.gguf --dry-run --mode all
```

### Uruchomienie na serwerze Linux

Pełny przebieg (`bench` + `server`):

```bash
python3 llamacpp/run_llamacpp.py \
  --gguf /sciezka/do/modelu.gguf \
  --image llamacpp-bench \
  --out ./out_llamacpp \
  --ctx 4096 \
  --mode all
```

Można też uruchomić tylko jeden etap (`--mode bench` albo `--mode server`).

### Argumenty CLI

| Argument | Domyślnie | Opis |
| --- | --- | --- |
| `--gguf` | *(wymagany)* | Ścieżka do pliku `.gguf` na hoście; jego katalog jest montowany w kontenerze jako `/models:ro` |
| `--image` | `llamacpp-bench` | Nazwa obrazu Dockera z `llama-bench` i `llama-server` |
| `--out` | `.` | Katalog wyjściowy dla plików CSV i katalogu `raw/` |
| `--ctx` | `4096` | Rozmiar kontekstu (`-c`) dla `llama-server` |
| `--dry-run` | `false` | Wypisuje listę poleceń `docker run ...` i kończy z kodem `0` |
| `--mode` | `all` | Tryb uruchomienia: `bench`, `server` lub `all` |

## 3. Opis trybów i wyników

Przed każdym wariantem (w obu trybach) skrypt sprawdza dostępną pamięć RAM przez `free -m` (kolumna `available`). Jeśli dostępna pamięć jest mniejsza niż `1500` MiB, wariant jest pomijany i zapisywany w CSV z błędem `low_ram`.

### Tryb `bench` (`llamacpp_bench.csv` + `raw/`)

Każdy wariant uruchamiany jest jako osobne wywołanie `docker run --rm --gpus all` z timeoutem `900` s (błąd jednego wariantu nie przerywa reszty). Wszystkie warianty używają `-p 512 -n 128 -r 2 -o csv`.

Macierz obejmuje:
- punkty odniesienia: `-ngl 0` (CPU), `-ngl 20` (częściowy offload), domyślne `-ngl` (`auto`),
- offload MoE na GPU z ekspertami na CPU (`-ngl 99`):
  - wariant A: `--n-cpu-moe 99`,
  - wariant B: `-ot ".ffn_.*_exps.=CPU"`,
- porównanie wątków `-t 3` vs `-t 4`,
- porównanie Flash Attention `-fa 0` vs `-fa 1`,
- porównanie KV cache `-ctk f16 -ctv f16` vs `-ctk q8_0 -ctv q8_0` (`q8_0` zawsze w parze z `-fa 1`).

Kolumny w `llamacpp_bench.csv`:

```text
variant,args,pp_tok_s,tg_tok_s,error
```

Surowe wyjścia każdego wariantu trafiają do `raw/<variant>.stdout.txt` (oraz `raw/<variant>.stderr.txt`, jeśli stderr jest niepuste).

### Tryb `server` (`llamacpp_server.csv` + `raw/`)

Dla każdego wariantu skrypt uruchamia `llama-server` w kontenerze z mapowaniem wyłącznie na loopback hosta (`-p 127.0.0.1:8089:8089`), flagami `-ngl 99 --n-cpu-moe 99 -c <ctx> --port 8089`, czeka na gotowość `GET http://127.0.0.1:8089/health`, a następnie wysyła stały prompt na `POST http://127.0.0.1:8089/completion` (`n_predict: 128`, `cache_prompt: false`, `temperature: 0.0`) i odczytuje `timings.prompt_per_second` oraz `timings.predicted_per_second`.

Porównywane warianty:
- `server_base`: bez spekulacji,
- `server_spec_ngram_mod`: z flagą `--spec-type ngram-mod` (jeśli binarka nie obsługuje tej flagi, błąd jest zapisywany w CSV i skrypt przechodzi dalej).

Kolumny w `llamacpp_server.csv`:

```text
variant,args,prompt_per_second,predicted_per_second,error
```

Logi kontenera i surowa odpowiedź JSON trafiają do `raw/`. Kontener jest zawsze sprzątany przez `docker rm -f` w bloku `finally`, także przy wyjątku, `Ctrl-C` lub sygnale `SIGTERM`.

## 4. Sprzątanie po testach

Po zakończeniu benchmarku usuń tymczasowy obraz Dockera z serwera:

```bash
docker rmi llamacpp-bench
```
