# Gegenprüfung des externen Qwen4-Optimierungs-Blueprints (2026-12-06)

Prüfgegenstand: `bundle/QWEN4_BLUEPRINT_REVIEW_INPUT.md`. Jede Behauptung ist **bestätigt**, **widerlegt**,
**teilweise** oder **nicht prüfbar** (Projektion oder Fremdmessung), mit Beleg. Geprüft ohne GPU gegen den
Worktree (Branch `qwen4-local-setup`, cb7afaf), den llama.cpp-Stand `llama.cpp-qwen4/` (a274a39 = b12992,
PR #33682 als Patch, CUDA-Toolkit 13.4 laut `build/CMakeCache.txt`), die GGUF-Shards, die Server-Logs, die
Messdaten im Hauptklon (`model-dev/qwen4-eval/RESULTS.md`, `model-dev/profile/RESULTS.md`) und die
Upstream-Quellen (GitHub-API, Hugging Face, Stand 2026-12-06 vormittags).

Zeilenangaben ohne Pfadpräfix meinen `llama.cpp-qwen4/`.

## 0 Harte Fakten aus dem GGUF (`gguf_mini.py`-Lauf über beide Shards)

| Größe | Wert | Quelle |
|---|---|---|
| Architektur | `qwen4exp`, 41 Blöcke (40 Trunk + `blk.40` MTP), 256 Experten, 8 aktiv | Metadaten Shard 1 |
| Experten je Trunk-Layer | gate 136 MiB (IQ4_XS) + up 136 MiB (IQ4_XS) + down 144 MiB (Q4_K) = **416 MiB** | Tensorgrößen, 40 Layer identisch |
| Experten `blk.40` | 528 MiB (Q5_K), gesamter MTP-Block **566 MiB** | Tensorgrößen |
| Layer-Typen | 30 GDN-Layer (`attn_qkv_gate`), 10 QSA-Attention-Layer, 1 MTP-Layer | Tensorzählung |
| Weitere Typen | attn q/k/v/out Q8_0, shexp Q8_0, `hc_*_down_inject` Q8_0, `hc_*_up` Q6_K, `output.weight` Q6_K 398 MiB, `token_embd` Q5_K, Router F32, Indexer BF16 | Tensorgrößen |
| Engram (Shard 2) | `per_layer_token_embd.weight` [128 × 160.003.584] IQ4_NL, 10,73 GiB = 11,52 GB | Shard 2 |

Damit ist die Tensor-Beschreibung des Blueprints in A4 **bestätigt** (bis auf „output 417 MB“: 398 MiB = 417 MB dezimal, dasselbe).

## 1 Diagnose-Tabelle: die sieben Funde

### Fund #1 „Nullsummen-Falle“ bei 131K (`-ncmoe 3 --moe-cache-mib 1500`)

- **VRAM-Ersparnis 0: bestätigt, nachgerechnet.** Budget-Schleife `src/llama-moe-cache.cpp:543-556`: `max_slots = layers × n_expert = 3 × 256 = 768`; `alloc_size` (Z. 487-500) für 769 Slots (768 + `n_zero` 0 + 1 Reserve-Slot) = 769 × 416/256 MiB ≈ **1.250 MiB ≤ 1.500 MiB**, also werden alle 768 Experten-Slots angelegt. Die drei ausgelagerten Layer sparen 1.248 MiB Modellgewichte, der Cache belegt ≈ 1.250 MiB: netto ≈ 0 (sogar +2 MiB). Gegenprobe mit den eigenen Messungen (`bundle/start.sh:22-23`): 3 Layer 23,2 GB, 5 Layer 22,6 GB. Rechnung: 5 × 416 − 1.500 = 580 MiB Ersparnis ≈ gemessene 0,6 GB. 262K: 9 → 13 Layer rechnerisch 4 × 416 = 1.664 MiB, gemessen 23,9 → 22,2 GB = 1,7 GB. Die Formel stimmt also auch für die anderen Stufen. **Folgerung:** der Cache lohnt erst ab > 3,6 ausgelagerten Layern; bei 1–3 Layern ist er reine Residenz mit Zusatzaufwand.
- **„3 Sync-Stalls pro Token“: Mechanismus bestätigt, Wortwahl nicht.** Für jeden gecachten Layer liest `impl::copy()` die Expert-IDs pro Ubatch per `ggml_backend_tensor_get_async` und ruft `ggml_backend_synchronize` (Z. 905-907), unabhängig davon, ob alles im Cache liegt. Das sind 3 Host-Synchronisationen pro Token. „Graph-Splits“ konnte ich nicht nachweisen (keine CPU-Operatoren im Decode-Graph, `cpu_share` ist 0). Gemessene Kosten: `bundle/start.sh:24` „≈ 0,4 ms/Token je Layer, der Cache versteckt das meiste“; `profile/RESULTS.md` §6/§9: resident f16 126,5 vs `-ncmoe 2` f16 119,0 tok/s. Der behauptete Decode-Gewinn von +6–8 % für `-ncmoe 0` ist aus unseren eigenen Zahlen abgeleitet und **plausibel, aber nicht gemessen**.
- **„Prefill halbiert, weil Prefill-Batches den Cache umgehen und aus pageable mmap-RAM lesen“: nicht belegt, Mechanismus teilweise widerlegt.** Richtig ist: Ubatches > 32 Tokens benutzen den Cache-Lookup nicht (`max_batch = 32`, Z. 381, 791; `docs/moe-cache.md:3` „Large batches still upload the experts they use“). Aber: der Scheduler-Copy-Callback `llama_context::sched_copy_experts` (`src/llama-context.cpp:3192-3256`) holt Experten, die im Cache liegen, **aus dem Cache-Bank auf dem Gerät** (`llama-moe-cache.cpp:830-862`, „large batches only read the cache“), nicht aus dem RAM. Bei 768/768 gecachten Experten kommt der Prefill der drei Layer also weitgehend ohne PCIe-Transfer aus. Die Zahl „4.500 → 2.200 tok/s“ vergleicht außerdem Unvergleichbares: 4.400–4.600 tok/s stammen aus llama-bench mit synthetischem 2–8K-Prompt und 2 Layern ohne Cache (`bundle/QWEN4.md:42`), 2.200 tok/s aus der echten OpenCode-Session mit Prompts bis 50K (`QWEN4.md:43`; die Einzelrequests im `qwen4-eval-server.log` zeigen 2.340–2.480 tok/s bei 3–13K). **Zu messen:** Prefill desselben echten Prompts bei `-ncmoe 0` gegen `-ncmoe 3` + Cache.
- **Empfehlung `-ncmoe 0` bei freiem Desktop: bestätigt sinnvoll.** Erwarteter Peak ≈ heutiger Peak (23,2 GB), weil die Ersparnis heute ohnehin 0 ist. Risiko: bei > 700 MiB Fremdbelegung bleibt nur die Stufe mit ≥ 5 Layern plus Cache.

### Fund #2 „PCIe / MoE-Cache: pageable statt pinned, `--load-mode none` pinnt nur die CPU-Experten“

- **Warnung im Log: bestätigt** (`bundle/logs/qwen4-eval-server.log:10`, ebenso `qwen4-longctx-524288.log:9`).
- **Pageable mit mmap, pinned mit `--load-mode none`: bestätigt im Code.** `src/llama-model-loader.cpp:1423-1431`: „avoid using a host buffer when using mmap“ ersetzt den `CUDA_Host`-Buffer durch den normalen CPU-Buffer. `src/llama-model.cpp:1352-1365` (`make_cpu_buft_list`) nimmt den Host-Buffer des ersten Geräts auf, solange nicht `--no-host`. `docs/moe-cache.md:10`: „The host experts are pinned with `-lm none`, `-lm mlock` and `-lm dio` … but not when they are mmap'd (the default).“
- **Engram bleibt per Lazy-Read ungepinnt: bestätigt.** `src/models/qwen4exp.cpp:218` erzeugt `per_layer_token_embd` mit `TENSOR_READ_LAZY`; `lazy_read::add` (`llama-model-loader.cpp:1185-1211`) aktiviert Lazy im Modus `auto` für Tensoren > 4 GiB (hier 10,7 GiB); `init_mappings` (Z. 1591-1593) legt die mmap auch dann an, wenn `--load-mode` nicht mmap ist („read_lazy also requires mmap; … usable even when --load-mode is not set to mmap“). Die Zeile 1500-1502 sagt ausdrücklich, dass die Lazy-Entscheidung nicht vom Load-Mode abhängt.
- **„Halbe PCIe-Uploadrate“: nicht prüfbar** ohne Messung; pageable vs. pinned ist aber der bekannte Faktor ~2 bei cudaMemcpy. Nur relevant, wenn wirklich Experten im RAM liegen (262K/524K); bei 131K mit `-ncmoe 0` gegenstandslos.
- **RAM-Budget (MemTotal 30.978 MiB, aktuell 4,7 GB belegt):** pinned und nicht auslagerbar wären 13 × 416 = 5,4 GB (262K) bzw. 25 × 416 = 10,4 GB (524K). Dazu Engram 11,5 GB als Page-Cache (verdrängbar) und Desktop 4–5 GB. 524K: 10,4 + 4,7 = 15,1 GB fest, 15,9 GB frei für den Engram-Cache → passt. **Nicht kombinierbar** mit dem Q8_0-Engram (21,8 GB) bei 524K und knapp bei 262K (5,4 + 4,7 + 21,8 = 31,9 GB > 30 GB): dann liest das Engram pro Token von der NVMe. Gemessener Host-Verbrauch heute bei 524K: 5,5 GB used + 21 GB Page-Cache (`qwen4-eval/RESULTS.md` §3). OOM-Risiko beim Laden gering, aber `OOMPolicy=continue`-Scope bleibt Pflicht.

### Fund #3 Sampling

- **llama.cpp-Defaults temp 0,8 / top_k 40 / top_p 0,95 / min_p 0,05 / presence 0: bestätigt** (`common/common.h:237-249`); `start.sh qwen4` setzt keine Sampling-Flags (`bundle/start.sh:34-37`).
- **Qwen4-Vorgaben: bestätigt** per offizieller Model Card (Qwen/Qwen4-35B-A3B README, Abschnitt „API Usage“): Thinking temp 1,0 / top_p 0,95 / top_k 20 / min_p 0 / presence 0 / repetition 1,0; Non-Thinking temp 0,7 / top_p 0,80 / top_k 20 / min_p 0 / presence 1,5 / repetition 1,0. Die Card warnt, dass höhere presence_penalty Sprachmischung und leichte Qualitätsverluste geben kann.
- **Nicht geprüft:** was OpenCode pro Request mitsendet (temperature, top_p). Die Server-Logs enthalten keine Request-Parameter. Vor dem Setzen der Profile im Schritt 2 einmal die Requests mitloggen; ein vom Client gesetztes `temperature` überschreibt Server-Defaults.
- **Hinweis:** llama.cpp wendet presence_penalty nur auf das Fenster `penalty_last_n = 64` an (`common/common.h:246`), vLLM/SGLang auf die ganze Sequenz. presence 1,5 wirkt hier also schwächer als in der Qwen-Referenz.
- „Sauberere Code-Generierung, bessere Spec-Akzeptanz“: **Projektion**, nur über G3 messbar.

### Fund #4 Reasoning-Steuerung

- **`--chat-template-kwargs enable_thinking` ist deprecated: bestätigt** (`qwen4-eval-server.log:4`: „deprecated. Use --reasoning on / --reasoning off instead“).
- **Vier Stufen off/low/high/xhigh im Template: bestätigt.** Eingebettetes Jinja-Template (aus Shard 1 extrahiert), Z. 98-100: `reasoning_effort not in ('xhigh', 'high', 'low', 'off')` → Exception; Z. 120: `'Reasoning effort is set to ' + effort + '.'` im System-Prompt; Default `high` (Z. 103). Model Card: dieselben vier Stufen, `enable_thinking=False` ≡ `reasoning_effort="off"`. **`medium` gibt es nicht** (Template wirft).
- **`--reasoning-effort` und `--reasoning-budget` existieren in diesem Stand: bestätigt** (`common/arg.cpp:3791-3810`; Budget landet in `sampling.reasoning_budget_tokens`, dazu `--reasoning-budget-message`). Der Server nimmt außerdem das OpenAI-Feld `reasoning_effort` im Request-Body an und prüft es gegen die Template-Stufen (`tools/server/server-common.cpp:1655-1670`); `chat_template_kwargs` im Body wird ebenfalls gemerged (Z. 1639-1642).
- **Falle, die der Blueprint nicht nennt:** setzt der Server `enable_thinking=false` als Default (so heute `start.sh:21`) und ein Request schickt `reasoning_effort: low`, wirft das Template „Conflicting thinking settings: enable_thinking=false with reasoning_effort=low“ (Template Z. 110-111; der Server löscht `enable_thinking` dabei nicht, `server-common.cpp:1646-1670`). Für umschaltbare Stufen muss der Server-Default `--reasoning-effort off` sein (Template Z. 102-103: `enable_thinking` none → effort = reasoning_effort), nicht `enable_thinking=false`.
- **`--reasoning-preserve` Default an: bestätigt** (`qwen4-eval-server.log:13`). Dass `preserve_thinking=false` alte Think-Blöcke vor der letzten User-Nachricht entfernt und so den Token-Präfix ändert: **bestätigt** im Template (Z. 175-189). Konsequenz für den Prefix-Cache korrekt; bei effort=off ohnehin ohne Belang.
- **OpenCode-Varianten gegen denselben Server: bestätigt (Nachtrag 2026-12-06).** Gegen einen mitschreibenden Dummy-Endpunkt geprüft: OpenCode 1.18.30 schreibt die Modell-`options` unverändert in den Request-Body (`reasoning_effort`, `chat_template_kwargs`, `temperature`, …; camelCase-Schlüssel werden verworfen). Ohne `options` sendet es keine Sampling-Parameter, die Server-Defaults gelten also. Umgesetzt in `bundle/opencode/opencode-qwen4.jsonc`.
- **„Beide G3-Fails sind typische effort=off-Flüchtigkeitsfehler“: nicht prüfbar, Hypothese.** Die Model Card warnt sogar, dass niedriger Effort in agentischen Aufgaben nicht automatisch schneller oder besser ist. Nur die G3-Messung mit low/high entscheidet das.

### Fund #5 Engram-Präzision

- **Unsloth-Dateien und Zahlen: bestätigt** (HF-API-Listing `engram/`): `Qwen4-35B-A3B-engram-Q8_0.gguf_file` 21.760.487.616 B = 21,76 GB, rel. RMSE 0,0053; Q5_1 15,36 GB, RMSE 0,0377; IQ4_NL 11,52 GB, RMSE 0,0758 (Unsloth-README im Ordner). 0,0758/0,0053 = 14,3 → „14× genauer“ bestätigt als RMSE-Verhältnis. Die Q8_0-Tabelle ist laut README byte-identisch zur Tabelle von UD-Q6_K/UD-Q8_K_XL.
- **`--ple` akzeptiert llama-server, Pfade beliebig: bestätigt** (`common/arg.cpp:3052-3060`, Alias für `--shard`, „paths may live anywhere, including on different drives“).
- **0 MiB VRAM, 16 Zeilen pro Token: bestätigt** (`bundle/QWEN4.md:24`; Q8_0-Zeile 128 Werte = 136 B, 16 × 136 ≈ 2,1 KiB pro Token).
- **„~6 % niedrigere KLD“: Projektion**, keine Quelle.
- **Speicherplatz:** `/` hat 45 GB frei, also passt Q8_0 (21,8 GB) oder Q5_1 (15,4 GB) dorthin. `/mnt/mimo` ist tabu (Vorgabe). Download nur nach Freigabe. RAM-Verträglichkeit: siehe Fund #2 (Q8_0 nur für das 131K-Profil ohne pinned Experten sinnvoll, Q5_1 für 262K/524K).

### Fund #6 Speculative Decoding

- **Issue #33673 existiert, offen, MTP-Tiefe ≥ 2 crasht: bestätigt** (GitHub, 6 Kommentare). Zusatz aus den Kommentaren: der Crash tritt auch bei `--parallel 1` auf (Woukim, PeterSoder) und einmal sogar mit Tiefe 1 nach mehreren Turns (brandheiss, q4_0-KV); unsere 175 Requests mit Tiefe 1 liefen durch (`qwen4-eval-server.log`). Lokal wurde Tiefe ≥ 2 nie getestet (`profile/RESULTS.md` §5).
- **„blk.40 frisst 588 MiB“: ungefähr bestätigt** (566 MiB im GGUF). Entfall des 1-GB-MTP-Prefill-Puffers ohne MTP-Draft-Kontext: plausibel, da der Draft-Kontext nur für `draft-mtp` entsteht.
- **DFlash2-Drafter: Existenz und Daten bestätigt** (HF `RadixArk/Qwen4-35B-A3B-Dflash2`, 790 MB Safetensors): 5 GQA-Layer, 395 M Parameter, Block 8 (Anker + 7), Sliding Window 2.048, Zielschichten 19/23/27/31/35. **Akzeptanzlängen überzeichnet:** Code (HumanEval/MBPP) 4,5–4,9, Mathe 5,0–5,8, MT-Bench 2,8–3,0, SPEED-Bench-Coding 3,9; gemessen in SGLang auf GB300 mit NVFP4-Target und Thinking an, 40K Kontext. „4,5–5,7 auf Code“ mischt Code und Mathe.
- **PR #33695: existiert, offen, in Umbau** (12 Kommentare, letzte Änderungen 2026-12-05). Inhalt wie behauptet: Capture am `attn_mix.cur` (`LLAMA_LAYER_INPUT_ATTN_MIX`), Konverter-Fix für den Tokenizer, Verweis auf `winjw7/llama.cpp@eba0494`. „Slot-0-Skip“ habe ich im Diff nicht gefunden. `--spec-type draft-dflash2` gibt es in a274a39 bereits (`common/arg.cpp:360`), der PR verbessert nur Capture und Konvertierung. Ohne den Capture-Fix meldet ein Nutzer 16 % Akzeptanz bei 50–100K in OpenCode (93 vs 133 tok/s mit MTP).
- **„204 tok/s real in OpenCode auf einer 3090, +35 % bis +85 %“: widerlegt nach den vorliegenden Fremddaten.** Die einzige 3090-Messung im PR (CyberZenSec, UD-IQ4_XS + Q8_0-Engram, q4_0-KV, `-ub 1024`): DFlash2-Q4_K 132 tok/s Code-Decode gegen **162,7 tok/s mit `draft-mtp`**; Code-Edit 280 vs 251; Thinking 196 vs 175; 61K-Prefill/Decode 108 vs 130 tok/s. Auf sm_86 gewinnt DFlash2 also nur bei Edit- und Thinking-Lasten, verliert bei Kurz-Code und langem Kontext. Die 428 tok/s aus dem PR-Text stammen von anderer Hardware (nicht genannt) mit UD-Q6_K und F16-KV.
- Netto-VRAM-Gewinn „+190 bis +365 MiB“: Rechnung (566 − 400 bzw. 566 − 223) nachvollziehbar, aber nicht gemessen; der DFlash2-Draft braucht zusätzlich einen eigenen KV-Cache (5.120 B/Token bei BF16 laut Model Card, bei 131K ≈ 640 MiB, falls nicht gefenstert) → **Gewinn möglicherweise negativ**, zu messen.

### Fund #7 Hybrid-Checkpoints & Kernel

- **„Default 8 Checkpoints“: widerlegt.** In diesem Build ist `n_ctx_checkpoints = 32` und `checkpoint_min_step = 8192` Default (`common/common.h:662-664`); `ctx_shift = false` ist Default (`common.h:600`). Der Server legt Checkpoints für rekurrente/hybride Modelle an (`tools/server/server-context.cpp:4365-4378`, Seq-Rm-Typ RS/FULL). `--ctx-checkpoints 32 --no-context-shift` wären also **wirkungslose Flags**; die Einträge in `bundle/profiles.json:13-15` für Qwen3.8 sind ebenso redundant, aber harmlos. „Nur alle 16K–65K ein Snapshot“ ist damit gegenstandslos.
- **GDN-Zustand ≈ 63 MiB: plausibel** (30 Layer × 4.096 × 128 × 4 B = 60 MiB plus Conv-Zustände). 32 Checkpoints ≈ 2 GiB Host-RAM: rechnerisch konsistent.
- **hc_post-Fusion greift nicht, +160 Launches/Token: bestätigt.** `src/models/qwen4exp.cpp:439-446` erzeugt `SIGMOID → SCALE(2.0) → DSV4_HC_POST` (3 Ops), `ggml/src/ggml-cuda/fusion.cu:1117` matcht nur die 4-Op-Kette `SCALE → SIGMOID → SCALE → DSV4_HC_POST`. PR #33707 (offen, +30/−5 Zeilen in `dsv4-hc.cu`, `dsv4-hc.cuh`, `fusion.cu`) behebt das; Fremdmessungen: +2,3 % tg128 auf MI308X, +3 % auf Vulkan/R9700, KL 0 gegen master. „+2,5–3,5 % Decode“ ist Fremdmessung, auf der 3090 nicht gemessen.
- **PR #33702 gemergt 2026-12-05 03:13 UTC: bestätigt**, 4+1 Zeilen in `src/models/qwen4exp.cpp`; unser Stand hat den alten Code (`qwen4exp.cpp:649`, `eh_proj` als `[2·n_embd, hc, n_tokens]`-Matmul). Gemessener Effekt (DGX Spark): MTP-Prefill-Malus 9,5 % → 7,3 %, also ≈ +2 % Prefill bei MTP an.

## 2 Empfehlungen

### A1 Sampling-Profile je Modus: **bestätigt** (Werte wie Model Card), Umsetzung nur mit Blick auf das, was OpenCode sendet (Fund #3).

### A2 Kalibriertes `reasoning_effort`: **bestätigt** mit Korrektur
Flags und Template stimmen (Fund #4). Umsetzung: Server-Default `--reasoning-effort off` statt `enable_thinking=false`; OpenCode-Varianten per Request-Feld `reasoning_effort` (zu verifizieren); `--reasoning-budget` als optionaler Deckel. Der behauptete Sprung 27/30 → 30/30 ist eine **Projektion**.

### A3 Engram Q8_0/Q5_1 per `--ple`: **bestätigt machbar**, Nutzen **nicht belegt**
Download 21,8 GB (nach Freigabe) auf `/`. Nur mit dem 131K-Profil ohne pinned Experten sinnvoll (Fund #2). Qualitätseffekt nur über G3/Long-Context messbar; ein KL-Vergleich ist bei Qwen4 wegen des Varianzbands (KL 0,03–0,06 zwischen korrekten Implementierungen, `QWEN4.md:88-91`) nicht aussagekräftig.

### A4 Trunk-Quant: **bestätigt** (Tensor-Scan §0; UD-Q4_K_M Shard 1 = 23.664.328.800 B = 23,66 GB auf HF). UD-Q4_K_M passt bei 131K nur mit ≥ 9 Layern im RAM + Cache: Download 23,7 GB, optional, niedrige Priorität.

### B1 Sofort-Gewinne
- `-ncmoe 0` bei 131K/freiem Desktop: **bestätigt sinnvoll** (Fund #1); Rechnung 20,52 + 1,40 + 0,9 ≈ 22,8–23,2 GB passt zur Messung. Prefill-Projektion „~4.400 statt 2.200“ **nicht belegt**.
- Stufenlogik „ab > 700 MiB erst ab `-ncmoe 6` den Cache zuschalten, sonst `-ncmoe 2` ohne Cache“: Design-Vorschlag; aus der Formel folgt: Cache nur bei ≥ 5 Layern (sonst Ersparnis < 600 MiB).
- `--load-mode none` ab 262K: **bestätigt** (Fund #2), RAM-Budget reicht ohne Q8_0-Engram.
- `scripts/moe-cache-tune.py`: **existiert** (Kopf: 2 Cache-Größen × 3 CPU-Shares, Replay der Routing-Spur). Laut `docs/moe-cache.md:10` bringt `--moe-cache-cpu-share` bei gepinnten Experten oft nichts; GPU-Lauf von einigen Minuten, niedrige Priorität.
- Patches: #33682 (bereits drin; „+56 %“ ist **unsere eigene Messung** `profile/RESULTS.md` §9: 61,9 → 96,5 tok/s bei 128K = +55,9 %, keine Fremdzahl); #33702 **gemergt, 5 Zeilen, risikoarm**; #33707 **offen, 30 Zeilen, Fremd-A/B vorhanden**; #33586 `-bs` **offen, ~800 Zeilen, experimentell**, laut Kommentaren ≈ 0 % auf einer 5090 bei top-k 20, Gewinn nur an langsamen Links; der „winjw7 Ampere-mmvf.cu-Patch“ ist **nicht auffindbar** (nicht im PR). Master-Update statt Cherry-Pick: master steht bei 7258196 (2026-12-05 22:22), #33682 ist weiterhin offen (Patch bleibt nötig); ich empfehle Cherry-Picks auf a274a39 statt eines Master-Sprungs.
- Issue #33687 **existiert** (mmq.cu:344 „invalid argument“ mit CUDA 13.1 auf sm_86/89 ab b12974). Unser Build b12992 ist mit **CUDA 13.4** (nicht 13.2) gebaut und läuft auf sm_86 → der Bug trifft diesen Build nachweislich nicht; bei einem Neubau trotzdem llama-bench gegenprüfen.

### B2 DFlash2: **Existenz bestätigt, Nutzen auf der 3090 nach Fremddaten nicht gegeben** (Fund #6). Paket 2 würde Download (0,8 GB), Konvertierung (Konverter-Fix noch im Umbau) und PR-Patch kosten, bei erwartetem Verlust gegen MTP auf Kurz-Code und langem Kontext. Nur sinnvoll, wenn Thinking-/Edit-Lasten dominieren.

### B3 Strata (`alesha-pro/Strata`, Branch `qwen4-opt`): **existiert** (Default-Branch, Push 2026-12-04). README-Behauptungen: 181,4 tok/s plain, 288,8 Prosa, 319,6 Code, 262K int8-KV in 23.954 MiB, CUDA 12.8, 300 W. „MTP Tiefe 4“ steht so nicht im README; der MTP-Pack nutzt ein 40,5K-Draft-Vokabular, Verifikationssemantik unbekannt. **Fremdmessung**, alesha-pro-Präzedenz E14 (Maya 1,7× plain lokal bestätigt, Qualitätsprüfung dünn). Außerhalb von Schritt 2.

### C1 `--ctx-checkpoints 32 --no-context-shift`: **widerlegt als Hebel** (bereits Default, Fund #7).

### C2 `-ub 256` für 524K: **Mechanismus bestätigt, Umfang unsicher**
Der 1.021-MiB-Puffer (`qwen4-eval/RESULTS.md` §3) passt exakt zu `n_ctx × n_ubatch × 4 B = 524.288 × 512 × 4 = 1.024 MiB`: die KQ-Maske und die Top-k-Masken-Kopien in `src/llama-graph.cpp:3677-3709` sind f32-Tensoren der Form [n_kv, n_ubatch]. Der Draft-Kontext übernimmt `n_ubatch` vom Target (`common/common.h:363`). `-ub 256` halbiert diese Tensoren also in **beiden** Kontexten (≈ 1 GB frei), das sind ≈ 2 Experten-Layer, nicht 4–5 („20..21 statt 25“). Nebenwirkung: kleinere Ubatches verlangsamen den Prefill. Der Log des gescheiterten 21-Layer-Starts ist nicht erhalten (nur die VRAM-Samples 11.277 → 21.815 MiB in `qwen4-eval/logs/longctx_524288_auto.vram`), die Allokation ist deshalb nur hergeleitet. **Zu messen:** 524K mit `-ub 256` und 23/22/21 Layern.

## 3 Zielkonfiguration des Blueprints

| Zeile | Bewertung |
|---|---|
| 131K: `-ncmoe 0`, Q8_0-Engram, DFlash2 oder MTP, effort=low, „~210–280 tok/s, ~4.500 Prefill, 30/30“ | `-ncmoe 0` bestätigt; Engram Download; DFlash2 nach Fremddaten langsamer als MTP; alle Zahlen Projektion |
| 262K: `-ncmoe 8..12` + `--load-mode none` + Tuning + Q5_1-Engram, `--ctx-checkpoints 32` | `-lm none` bestätigt; 8 Layer sprengen das Budget (9 Layer = 23,9 GB gemessen); Checkpoints-Flag wirkungslos; Engram Download |
| 524K: `-ncmoe 20..21` dank `-ub 256`, `-lm none` + Cache | `-ub 256` bringt ≈ 2 Layer, nicht 4–5; zu messen |

## 4 Priorisierte Liste

**Belegt und ohne Download/Code-Risiko (Paket 1, nur Konfiguration, je einzeln messen):**
1. 131K: `-ncmoe 0` ohne Cache bei ≤ 700 MiB Fremdbelegung; Stufen darüber mit ≥ 5 Layern + Cache. Messen: Decode kurz/nach 36K, Prefill desselben echten Prompts, VRAM-Peak.
2. Reasoning: `--reasoning-effort off` statt `enable_thinking=false` als Server-Default; OpenCode sendet `reasoning_effort` pro Modellvariante (geprüft); dann G3 P2/P3 mit low und high gegen 10/11 und 8/10.
3. Sampling-Defaults je Modus (A1) nach Request-Log-Prüfung; G3 mitmessen.
4. 262K/524K: `--load-mode none` (pinned Experten, RAM-Rechnung in Fund #2); Messen: echter Code-Prefill (839 bzw. 495 tok/s heute), Decode, `free -m`.
5. 524K: `-ub 256`, dann Layer-Stufe 23/22/21 testen; Prefill-Kosten mitmessen.

**Code-Patches mit kleinem Risiko (Paket 1b, nach Freigabe):**
6. Cherry-Pick #33702 (gemergt, 5 Zeilen): llama-bench Prefill mit MTP vorher/nachher.
7. Patch #33707 (offen, 30 Zeilen): llama-bench tg128 vorher/nachher; Fremddaten sagen +2–3 %.

**Braucht Download (Freigabe, Platz nur auf `/`, 45 GB frei):**
8. Engram Q8_0 (21,8 GB) für das 131K-Profil, Q5_1 (15,4 GB) für 262K/524K; Nutzen nur über G3/Long-Context belegbar.
9. DFlash2 (0,8 GB + Konvertierung + PR #33695): niedrige Priorität, Fremddaten sprechen auf der 3090 gegen einen Gewinn.
10. UD-Q4_K_M (23,7 GB): optional.

**Widerlegt oder entfallen:**
- „Default 8 Checkpoints“, `--ctx-checkpoints 32 --no-context-shift` als Hebel (bereits Default).
- „Prefill halbiert, weil Prefill-Batches aus pageable RAM lesen“: Vergleich synthetisch vs. real; Large-Batch-Kopien kommen aus dem Cache.
- „204 tok/s in OpenCode / +35–85 % durch DFlash2 auf der 3090“: einzige 3090-Fremdmessung zeigt MTP vorn.
- „#33682 +56 %“ als Fremdzahl: es ist unsere eigene Messung.
- „CUDA 13.2“: das Toolkit ist 13.4, der Build läuft; #33687 trifft ihn nicht.
- `-bs` + „winjw7 Ampere-mmvf-Patch“: Patch nicht auffindbar, Nutzen laut PR-Kommentaren ≈ 0 auf schnellen Links.
- Strata als Teil dieses Setups: externe Engine, Fremdzahlen, außerhalb des Auftrags.

**Nicht geprüft (bewusst):** Tool-Call-Verhalten unter reasoning_effort ≠ off, OpenCode-Request-Inhalt, jede tok/s-Zahl des Blueprints (alle Projektion oder Fremdmessung).

## 5 Nachtrag: Messergebnisse (2026-12-06, Details und Rohdaten in `QWEN4.md` „Package 1“)

| Behauptung des Blueprints | Ergebnis |
|---|---|
| Fund #1: `-ncmoe 0` spart Prefill und Decode, kein VRAM-Nachteil | **bestätigt**: 30K-Prompt Prefill 2.241 → 3.373 tok/s (+50 %), Decode 129,8 → 135,9 (+5 %), Peak 23.431 → 23.385 MiB |
| „~4.500 tok/s Prefill“ | **nicht erreicht**: 3.373 tok/s bei einem echten 30K-Prompt (4.400 nur im synthetischen llama-bench pp2048) |
| `--load-mode none` ab 262K | **bestätigt**: 30K-Prompt Prefill 1.149 → 1.619 tok/s, Decode +7 %; 240K-Haystack 839 → 1.676 tok/s; RAM used 4,2 → 10,1 GB |
| `-ub 256` bei 524K: 20–21 statt 25 Layer | **teilweise**: 21 Layer starten (23,6 GB), die Stufen sind jetzt 22/25/28, also ≈ 2–3 Layer gewonnen, nicht 4–5 |
| #33702/#33707: +2,5–3,5 % Decode | **bestätigt und übertroffen**: llama-bench tg128 +5,2 / +3,2 / +2,5 % bei 0 / 32K / 80K, Server +1,9 % |
| Q8_0-Engram: Qualitätsgewinn | **nicht messbar**: G3 29/29/29 gegen 29/29/27 mit IQ4_NL, innerhalb der Streuung; Decode im Agentenbetrieb gleich (147–153 vs 144 tok/s) |
| Qwen-Sampling statt llama.cpp-Defaults | **nicht messbar**: 28/30 mit Defaults gegen 29/29/29 |
| reasoning low schließt 27 → 30/30 | **widerlegt als Qualitätshebel, bestätigt als Zeithebel**: low 29/28/29, off 29/29/29, aber low braucht 5–11 min je Lauf statt 6–29 min |
| DFlash2: 205–300 tok/s | **widerlegt auf der 3090**: 120,5 tok/s gegen 138,5 mit MTP (Akzeptanz 28 %) |
| Checkpoints-Flags | wirkungslos, nicht gesetzt |

Einordnung der Qualität: ein frischer Lauf der exakten Konfiguration vom 5.12. ergab 29/30 (damals 27/30). Die
Tag-zu-Tag-Streuung des Gates (±2) ist so groß wie jeder Hebel-Effekt. Der belegte Gewinn von Paket 1 ist Geschwindigkeit
und Zeit pro Aufgabe, nicht Trefferquote.

Zwischenfall: um 04:39 tötete der Kernel einen `python3`-Prozess mit 23 GB anonymem RSS, den der OpenCode-Agent während P3
als Test seiner eigenen Lösung gestartet hatte (wahrscheinlich die Auswertung von `=9^9^9` als Python-Bigint). Der
Prozess lief im Scope der Claude-Desktop-App, die damit beendet wurde; der llama-server im eigenen Scope überlebte.
Seitdem laufen G3-Matrix und Tests in eigenen Scopes mit `MemoryMax` und `ulimit -v`.
