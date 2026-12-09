# bench.py – Ollama Model Benchmark

Skrypt `bench.py` mierzy wydajność i podstawową jakość odpowiedzi modeli uruchamianych przez Ollama (domyślnie w kontenerze Dockera na systemie Linux/Debian). Korzysta wyłącznie z biblioteki standardowej Pythona 3.9+ (bez zewnętrznych zależności).

## Wymagania

- Python 3.9+
- Do pełnego uruchomienia na serwerze Linux:
  - działające API Ollama (domyślnie `http://127.0.0.1:11434`),
  - opcjonalnie: `nvidia-smi` (VRAM), `free` (RAM), `docker` (RSS kontenera). Brak któregokolwiek narzędzia powoduje zapis pustej wartości w `results.csv` bez przerywania testu.
- Tryb `--dry-run` działa także na Windowsie bez Ollamy i bez narzędzi systemowych.

## Użycie

### Podgląd planu (`--dry-run`)

```bash
python bench.py --dry-run --models a,b --ctx 4096,8192 --max-gpu-layers '{"a":20,"b":15}'
```

Na Windows (CMD):

```cmd
python bench.py --dry-run --models a,b --ctx 4096,8192 --max-gpu-layers "{\"a\":20,\"b\":15}"
```

Na Windows PowerShell 5.1 (wymaga eskejpowania cudzysłowów wewnątrz apostrofów):

```powershell
python bench.py --dry-run --models a,b --ctx 4096,8192 --max-gpu-layers '{\"a\":20,\"b\":15}'
```

### Uruchomienie benchmarku na serwerze

```bash
python3 bench.py \
  --host http://127.0.0.1:11434 \
  --models llama3.2:3b,qwen2.5:7b \
  --ctx 4096,8192 \
  --max-gpu-layers '{"llama3.2:3b":28,"qwen2.5:7b":16}' \
  --out ./bench_out \
  --container ollama
```

## Argumenty CLI

| Argument | Domyślnie | Opis |
| --- | --- | --- |
| `--host` | `http://127.0.0.1:11434` | Adres bazowy API Ollama |
| `--models` | *(wymagany)* | Lista modeli rozdzielona przecinkami, np. `a,b,c` |
| `--ctx` | `4096,8192` | Lista rozmiarów kontekstu `num_ctx` rozdzielona przecinkami |
| `--gpu-layers` | `0,max,auto` | Warianty `num_gpu`: liczba całkowita (`>= 0`), `max` (wartość z `--max-gpu-layers`) lub `auto` (bez wysyłania `num_gpu`) |
| `--max-gpu-layers` | *(brak)* | JSON mapujący nazwę modelu na maks. liczbę warstw mieszczących się w VRAM, np. `{"a":20,"b":15}` |
| `--out` | `.` | Katalog wyjściowy dla `results.csv` i `answers/` |
| `--container` | `ollama` | Nazwa kontenera Dockera do odczytu RSS (`docker stats`) |
| `--dry-run` | `false` | Wypisuje plan prób i ścieżki plików wyjściowych bez łączenia się z Ollamą i bez wołania narzędzi systemowych |
| `--skip-quality` | `false` | Pomija 5 wbudowanych zadań jakościowych |
| `--keep-alive` | `0` | Parametr `keep_alive` po zakończeniu próby (przy `0` skrypt wyładowuje model i czeka na zniknięcie z `/api/ps`) |

### Zachowanie przy braku `--max-gpu-layers`

Domyślna lista wariantów `--gpu-layers` to `0,max,auto`. Jeśli `--gpu-layers` zawiera `max` (w tym przy wartości domyślnej), a argument `--max-gpu-layers` nie został podany lub brakuje w nim któregoś modelu z `--models`, skrypt kończy działanie z czytelnym błędem użycia i kodem wyjścia `2` (zarówno w trybie normalnym, jak i w `--dry-run`). Jeśli nie chcesz używać wariantu `max`, podaj jawnie `--gpu-layers` bez `max` (np. `--gpu-layers 0,auto`).

## Wyniki

### `results.csv`

Dopisuje po jednym wierszu po każdej próbie (nagłówek zapisywany raz):

```text
timestamp,model,num_ctx,num_gpu,load_s,ttft_s,prompt_tok_s,gen_tok_s,eval_count,prompt_eval_count,vram_mib_peak,ram_used_mib_peak,container_rss_mib_peak,error
```

- `load_s`, `prompt_tok_s`, `gen_tok_s`: obliczane z odpowiedzi `POST /api/generate` (`stream: false`, `temperature: 0`, `num_predict: 256`).
- `ttft_s`: dodatkowe żądanie `POST /api/generate` (`stream: true`, `num_predict: 1`) na już załadowanym modelu; mierzony czas do pierwszej niepustej linii strumienia.
- `vram_mib_peak`, `ram_used_mib_peak`, `container_rss_mib_peak`: maksima próbkowane w tle co 1 s podczas próby.
- Ochrona RAM: przed każdą próbą sprawdzana jest kolumna `available` z `free -m`; jeśli wynosi `< 1500` MiB, próba jest pomijana i zapisywana z `error=low_ram`.
- Timeout pojedynczego żądania HTTP wynosi `900` s; błędy są zapisywane w kolumnie `error`, a benchmark kontynuuje kolejne próby.
- Po próbie (gdy `--keep-alive` wynosi `0`) model jest wyładowywany (`keep_alive: 0`) i skrypt czeka na zniknięcie go z `GET /api/ps`.

### Zadania jakościowe (`answers/<model>/`)

Uruchamiane dla każdego modelu z `num_gpu=auto` i `num_ctx=4096` (chyba że podano `--skip-quality`). Nazwa katalogu modelu ma znaki spoza `[A-Za-z0-9._-]` zamienione na `_`.

Zapisywane pliki:
- `1_summary_en.txt` – streszczenie akapitu EN w 2 zdaniach (`valid=manual`)
- `2_invoice_json.txt` – ekstrakcja danych z faktury z `"format": "json"` (auto-check JSON: `tak`/`nie`)
- `3_tool_call.txt` – wywołanie `get_weather(city, unit)` w JSON (auto-check: poprawny JSON, `name=="get_weather"`, `"Gda"` w `arguments.city` → `pass`/`fail`)
- `4_python_fn.txt` – funkcja `def is_palindrome(s: str) -> bool` testowana w izolowanym podprocesie z timeoutem 10 s (`pass`/`fail`)
- `5_pl_question.txt` – odpowiedź po polsku na pytanie o RAM vs VRAM (`valid=manual`)
- `quality.csv` – zestawienie automatycznych sprawdzeń (`task,valid,note`)
