# Temat 28: nowe małe modele na GTX 960 (4 GB)

Stan 16.12.2026: **uruchomione i opublikowane** (strona `benchmarks/small-models-4gb.html` w repo homelab-hours.github.io, poprawiana ręcznie; `./run.sh page` daje tylko szkic). Surowe wyniki w `out/`; komórka qwen3.5 CPU 4k na stronie pochodzi z powtórki (7,2 zamiast 5,1 tok/s).

Na serwerze: `cd ~/bench/topic28`, potem:

| Komenda | Co robi | Pobiera |
| --- | --- | --- |
| `./run.sh check` | GPU, RAM, dysk, które modele są | nic |
| `nohup ./run.sh all > run.log 2>&1 &` | pull → info → szybkość → narzędzia → Needle → szkic strony | ok. 7,1 GB (Nanbeige 2,8 + Gemma 4 E2B 4,3) + obraz Pythona i ~30 MB Needle |
| `Q6=1 ./run.sh all` | jak wyżej plus Nanbeige Q6_K | +3,7 GB |
| `E4B=1 ./run.sh all` | jak wyżej plus Gemma 4 E4B (QAT) | +6,1 GB |
| `./run.sh llamacpp` | tylko gdy Ollama nie załaduje Nanbeige | kilka GB (obrazy CUDA), długa kompilacja |

Porównanie: nowe Nanbeige4.3-3B i `gemma4:e2b-it-qat` kontra `qwen3.5:4b`, `qwen3:4b`, `gemma3:4b`
(już na serwerze), plus Needle 3 (Cactus, 121M parametrów, tylko CPU) w samych wywołaniach narzędzi.
Dodatkowo tylko w `tools`: `Qwen3-30B-A3B` (UD-IQ2_M, już na serwerze), czy większy model MoE z częścią na CPU wygrywa z małymi.
Flagę `Q6=1` / `E4B=1` trzeba podać też przy osobnym `info`, `speed` i `tools`.

Wyniki:
- `out/info.json`: CPU, RAM, GPU, sterownik, system, wersja Ollamy i jej ustawienia; dla modeli rozmiar pliku,
  parametry, kwantyzacja, licencja i warstwy na GPU przy 4k i 8k. Bez nazw hostów i adresów.
- `out/small-models-4gb.html`: szkic strony w układzie `benchmarks/gtx960.html` (`./run.sh page` generuje ponownie).
  Ocenę jakości i sekcję „What we did not test” trzeba dopisać ręcznie przed publikacją.
- `out/speed/results.csv`: tok/s, czas pierwszego tokenu, VRAM, RAM (GPU auto i sam CPU, kontekst 4k i 8k);
  `out/speed/answers/`: 5 zadań jakościowych z `../bench.py`. Modele rozumujące mogą tam mieć ucięte odpowiedzi
  (limit 512 tokenów), więc przed pokazaniem w filmie przeczytaj pliki.
- `out/tools/summary.csv`: trafne wywołania z 16 poleceń (12 z narzędziem, 4 bez) i mediana czasu;
  `out/tools/results.csv`: każdy przypadek.

Uwagi:
- Skrypt trzyma lock w `/run/jarvis-locks`, więc serwer nie uśpi się w trakcie, i nie wystartuje, gdy pipeline renderuje.
- Jarvis i paperless-gpt używają tej samej Ollamy; równoległe zapytania zaniżą wyniki.
- Nanbeige wymaga llama.cpp z architekturą `nanbeige`. Nie wiadomo, czy Ollama 0.40.17 ją ma: błąd ładowania to też wynik.
- Needle: API wg dokumentacji Cactus, nieuruchamiane; jeśli pakiet nie działa na x86_64, zobaczysz to w `summary.csv`.
- Gemma 4: testujemy tylko tekst (bez obrazu i dźwięku). Plik E2B ma 4,3 GB, więc na karcie 4 GB spodziewaj się
  części warstw na CPU. Ollama 0.40.20 zmieniła wywołania narzędzi Gemmy 4, a na serwerze jest 0.40.17:
  słaby wynik w `tools` może od tego zależeć.
- Źródła: huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF, cactuscompute.com/needle, ollama.com/library/gemma4.
